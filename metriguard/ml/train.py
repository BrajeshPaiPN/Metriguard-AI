"""Training script for MetriGuard AI's custom self-made ML models.

Generates synthetic + dataset-enriched training corpora and trains:
1. ``char_ocr_cnn.pt`` — PyTorch 2D Convolutional Neural Network (CharOCRCNN)
   for character recognition from normalized 32x32 glyph patches + geometry.
2. ``field_retriever.joblib`` — Multi-feature TF-IDF (char + word n-grams) +
   Logistic Regression classifier for retrieving statutory declaration fields
   and values from OCR text lines.
3. ``training_metrics.json`` — Validation accuracy, macro/weighted F1, loss
   curves, per-class metrics, and top confusion pairs for AIML evaluation.

Usage:
    python3 -m metriguard.ml.train
"""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from torch.utils.data import DataLoader, TensorDataset

from ..core.enums import DeclarationField as DF
from .char_features import CHAR_VOCAB, CNN_PATCH_SIZE, extract_cnn_batch
from .char_ocr import MODEL_PATH as CHAR_MODEL_PATH
from .char_ocr import build_char_cnn
from .field_retriever import MODEL_PATH as FIELD_MODEL_PATH
from .field_retriever import NONE_LABEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

METRICS_PATH = CHAR_MODEL_PATH.parent / "training_metrics.json"

_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_fonts(sizes: tuple[int, ...]) -> list[ImageFont.FreeTypeFont]:
    fonts: list[ImageFont.FreeTypeFont] = []
    for path in _FONT_PATHS:
        if os.path.exists(path):
            for sz in sizes:
                try:
                    fonts.append(ImageFont.truetype(path, sz))
                except OSError:
                    pass
    if not fonts:
        for sz in sizes:
            try:
                fonts.append(ImageFont.load_default(size=sz))
            except TypeError:
                fonts.append(ImageFont.load_default())
    return fonts


def _render_char_mask(
    ch: str,
    font: ImageFont.FreeTypeFont,
    rng: random.Random,
    augment: bool = True,
) -> np.ndarray | None:
    """Render a single character and return its tight binary foreground mask."""
    canvas_size = 96
    bg_val = rng.randint(205, 255) if augment else 255
    fg_val = rng.randint(0, 80) if augment else 0

    img = Image.new("L", (canvas_size, canvas_size), color=bg_val)
    draw = ImageDraw.Draw(img)
    draw.text((canvas_size // 2, canvas_size // 2), ch, font=font, fill=fg_val, anchor="mm")
    arr = np.array(img, dtype=np.uint8)

    if augment:
        # Random rotation (-8 to +8 deg) and slight shear.
        if rng.random() < 0.70:
            angle = rng.uniform(-8.0, 8.0)
            m = cv2.getRotationMatrix2D((canvas_size / 2, canvas_size / 2), angle, rng.uniform(0.92, 1.08))
            arr = cv2.warpAffine(
                arr, m, (canvas_size, canvas_size),
                borderValue=bg_val, flags=cv2.INTER_LINEAR,
            )
        # Random slight blur (camera softness / downscaling).
        if rng.random() < 0.40:
            arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.3, 0.9))
        # Random sensor noise.
        if rng.random() < 0.35:
            noise = rng.normalvariate(0, 1)
            sigma = rng.uniform(3.0, 9.0)
            np_rng = np.random.default_rng(int(abs(noise) * 10000) + rng.randint(0, 99999))
            noisy = arr.astype(np.float32) + np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)
            arr = np.clip(noisy, 0, 255).astype(np.uint8)

    mask = cv2.adaptiveThreshold(
        arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 8,
    )

    if augment and rng.random() < 0.30:
        k = np.ones((2, 2), np.uint8)
        if rng.random() < 0.5:
            mask = cv2.dilate(mask, k, iterations=1)
        else:
            mask = cv2.erode(mask, k, iterations=1)

    ys, xs = np.where(mask > 0)
    if ys.size < 4 or xs.size < 2:
        return None
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def train_char_ocr(save_path: Path = CHAR_MODEL_PATH, epochs: int = 16) -> dict:
    """Generate synthetic glyph dataset and train the custom PyTorch CNN."""
    rng = random.Random(42)
    torch.manual_seed(42)
    np.random.seed(42)

    sizes = (11, 13, 16, 20, 24, 28, 34, 40)
    fonts = _load_fonts(sizes)
    logger.info("Loaded %d font/size variants for PyTorch CNN OCR training.", len(fonts))

    masks: list[np.ndarray] = []
    labels: list[str] = []

    for ch in CHAR_VOCAB:
        for font in fonts:
            clean = _render_char_mask(ch, font, rng, augment=False)
            if clean is not None:
                masks.append(clean)
                labels.append(ch)
            for _ in range(7):
                aug = _render_char_mask(ch, font, rng, augment=True)
                if aug is not None:
                    masks.append(aug)
                    labels.append(ch)

    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)

    logger.info("Extracting 32x32 CNN patches for %d glyph samples across %d classes...", len(masks), len(classes))
    patches, geom = extract_cnn_batch(masks, size=CNN_PATCH_SIZE)

    idx_all = np.arange(len(y_idx))
    idx_train, idx_val = train_test_split(
        idx_all, test_size=0.12, stratify=y_idx, random_state=42
    )

    train_ds = TensorDataset(
        torch.from_numpy(patches[idx_train]),
        torch.from_numpy(geom[idx_train]),
        torch.from_numpy(y_idx[idx_train]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(patches[idx_val]),
        torch.from_numpy(geom[idx_val]),
        torch.from_numpy(y_idx[idx_val]),
    )
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_char_cnn(len(classes)).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None
    history: list[dict] = []

    logger.info("Training PyTorch CharOCRCNN (%d params) on %s (%d train / %d val)...", param_count, device, len(idx_train), len(idx_val))
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0
        for bx, bg, by in train_loader:
            bx, bg, by = bx.to(device), bg.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx, bg)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            total_train += len(by)
        scheduler.step()

        model.eval()
        correct = 0
        total_val = 0
        with torch.no_grad():
            for bx, bg, by in val_loader:
                bx, bg, by = bx.to(device), bg.to(device), by.to(device)
                preds = model(bx, bg).argmax(dim=1)
                correct += int((preds == by).sum().item())
                total_val += len(by)

        train_loss = running_loss / max(1, total_train)
        val_acc = correct / max(1, total_val)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4)})
        logger.info("Epoch %02d/%02d — train_loss: %.4f | val_acc: %.2f%%", epoch, epochs, train_loss, val_acc * 100.0)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.cpu()
        model.load_state_dict(best_state)
    model.eval()

    # Final validation evaluation for metrics report.
    y_true_val: list[int] = []
    y_pred_val: list[int] = []
    with torch.no_grad():
        for bx, bg, by in val_loader:
            preds = model(bx, bg).argmax(dim=1)
            y_true_val.extend(by.tolist())
            y_pred_val.extend(preds.tolist())

    macro_f1 = float(f1_score(y_true_val, y_pred_val, average="macro"))
    weighted_f1 = float(f1_score(y_true_val, y_pred_val, average="weighted"))

    cm = confusion_matrix(y_true_val, y_pred_val)
    np.fill_diagonal(cm, 0)
    conf_pairs = []
    flat_top = np.argsort(cm.ravel())[::-1][:10]
    for flat_idx in flat_top:
        r, c = divmod(int(flat_idx), len(classes))
        cnt = int(cm[r, c])
        if cnt > 0:
            conf_pairs.append({"true": classes[r], "pred": classes[c], "count": cnt})

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "CharOCRCNN(Conv32-64-128+Geom2->FC192)",
            "patch_size": CNN_PATCH_SIZE,
            "classes": classes,
            "val_acc": best_acc,
            "macro_f1": macro_f1,
            "state_dict": model.state_dict(),
        },
        save_path,
    )
    logger.info("Saved PyTorch CNN OCR model to %s (%.2f MB)", save_path, save_path.stat().st_size / 1e6)
    _save_sample_glyph_grid(masks, labels)

    return {
        "model": "CharOCRCNN (PyTorch)",
        "num_samples": len(masks),
        "num_classes": len(classes),
        "parameters": param_count,
        "val_accuracy": round(best_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "history": history,
        "top_confusions": conf_pairs,
    }


def _save_sample_glyph_grid(
    masks: list[np.ndarray],
    labels: list[str],
    out_dir: Path | None = None,
) -> Path:
    """Save a contact-sheet PNG of sample synthetic training glyphs."""
    root = Path(__file__).resolve().parents[2]
    target_dir = out_dir or (root / "data" / "synthetic_samples")
    target_dir.mkdir(parents=True, exist_ok=True)

    cell = 44
    cols = 16
    sample_indices = list(range(0, min(len(masks), 16 * 8 * 24), max(1, len(masks) // 128)))[:128]
    rows = max(1, (len(sample_indices) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for idx, m_idx in enumerate(sample_indices):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * cell
        glyph = masks[m_idx]
        gh, gw = glyph.shape[:2]
        scale = min(28.0 / max(1, gh), 28.0 / max(1, gw))
        nw, nh = max(1, int(gw * scale)), max(1, int(gh * scale))
        resized = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
        pil_g = Image.fromarray(255 - resized).convert("RGB")
        sheet.paste(pil_g, (x0 + (cell - nw) // 2, y0 + (cell - nh) // 2 - 4))
        draw.text((x0 + 3, y0 + cell - 12), labels[m_idx], fill=(120, 120, 120))
        draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(230, 230, 230))

    grid_path = target_dir / "synthetic_glyph_grid.png"
    sheet.save(grid_path)
    logger.info("Saved synthetic glyph sample grid to %s", grid_path)
    return grid_path


def _build_field_training_corpus() -> tuple[list[str], list[str]]:
    """Build an enriched training corpus of Indian commodity label lines."""
    rng = random.Random(123)
    texts: list[str] = []
    labels: list[str] = []

    def add(label: str, samples: list[str]) -> None:
        for s in samples:
            texts.append(s)
            labels.append(label)
            noisy = (
                s.replace("I", "l")
                .replace("rt", "n")
                .replace("ri", "d")
                .replace("ty", "w")
            )
            if noisy != s:
                texts.append(noisy)
                labels.append(label)

    brands = ["NutriWave", "Crispo", "PureGlow", "AromaBean", "Alpine Swiss", "FreshMart", "VedaHerb", "Parle", "Britannia", "Haldiram"]
    companies = [
        "NutriWave Foods Pvt Ltd", "AromaBean Roasters Pvt Ltd", "PureGlow Cosmetics Pvt Ltd",
        "Continental Gourmet Imports Pvt Ltd", "Crispo Snacks India LLP", "Himalaya Wellness Co",
        "Sunrise Agro Industries Ltd", "Metro Consumer Products Pvt Ltd",
        "Britannia Industries Ltd", "ITC Limited Foods Division",
    ]
    cities = [
        "Plot 14, MIDC Industrial Estate, Pune, Maharashtra 411019",
        "Survey 88, Chikmagalur, Karnataka 577101",
        "Unit 7, Baddi Industrial Area, Himachal Pradesh 173205",
        "Warehouse 22, Andheri East, Mumbai, Maharashtra 400059",
        "Sector 18, Gurugram, Haryana 122015",
        "12/B, Peenya Industrial Area, Bengaluru, Karnataka 560058",
        "Regd. Office: 5/1A, Hungerford Street, Kolkata 700017",
    ]
    generics = [
        "Rolled Oats", "Extruded Snack Mix", "Moisturising Face Cream",
        "Roasted & Ground Coffee", "Filled Wafer Biscuits", "Instant Noodles",
        "Herbal Shampoo", "Dishwash Liquid Gel", "LED Desk Lamp", "Glucose Biscuits",
    ]
    quantities = [
        "45 g", "50 g", "90 g", "100 g", "200 g", "250 g", "500 g", "1 kg",
        "200 ml", "250 ml", "500 ml", "750 ml", "1 L", "10 Units", "10 N",
    ]

    dataset_dir = Path(__file__).resolve().parents[2] / "legal_metrology_dataset"
    for fname in ("annotations.json", "back_annotations.json"):
        fpath = dataset_dir / fname
        if not fpath.exists():
            continue
        try:
            records = json.loads(fpath.read_text(encoding="utf-8"))
            for rec in records:
                if pname := str(rec.get("product_name", "")).strip():
                    generics.append(pname)
                if bname := str(rec.get("brand_or_manufacturer", "")).strip():
                    brands.append(bname)
                    companies.append(bname)
                if qty := str(rec.get("net_quantity", "")).strip():
                    quantities.append(qty)
                if place := str(rec.get("manufacturing_places", "")).strip():
                    cities.append(place)
        except Exception as exc:
            logger.warning("Could not read %s: %s", fpath, exc)

    for _ in range(180):
        price = f"{rng.randint(10, 1999)}.{rng.choice(['00', '50'])}"
        cur = rng.choice(["Rs.", "₹", "INR", "Rs"])
        prefix = rng.choice(["Maximum Retail Price:", "MRP:", "M.R.P.", "MRP", "Retail Sale Price:", "M.R.P. Rs."])
        suffix = rng.choice(["", " (inclusive of all taxes)", " (incl. of all taxes)", "/-"])
        add(DF.RETAIL_SALE_PRICE.value, [f"{prefix} {cur} {price}{suffix}"])

        qty = rng.choice(quantities)
        qpref = rng.choice(["Net Quantity:", "Net Qty:", "Net Wt:", "Net Wt.", "Net Weight:", "Quantity:", "Net Content:"])
        add(DF.NET_QUANTITY.value, [f"{qpref} {qty}"])

        usp = f"{rng.uniform(0.2, 15.0):.2f}"
        unit = rng.choice(["g", "ml", "kg", "unit"])
        add(DF.UNIT_SALE_PRICE.value, [f"Unit Sale Price: Rs. {usp} per {unit}", f"USP: ₹{usp}/{unit}"])

        comp = rng.choice(companies)
        mpref = rng.choice(["Manufactured by:", "Mfd by:", "Mfg by:", "Mfd. by:", "Marketed by:"])
        add(DF.MANUFACTURER_NAME.value, [f"{mpref} {comp}"])
        add(DF.MANUFACTURER_ADDRESS.value, [rng.choice(cities)])
        add(DF.PACKER_NAME.value, [f"{rng.choice(['Packed by:', 'Pkd by:', 'Pkd. by:'])} {comp}"])
        add(DF.IMPORTER_NAME.value, [f"{rng.choice(['Imported by:', 'Imported & Marketed by:'])} {comp}"])

        mo = f"{rng.randint(1, 12):02d}"
        yr = rng.randint(2024, 2027)
        dpref = rng.choice(["Mfg Date:", "Date of Manufacture:", "Mfd:", "Manufactured on:", "Mfg. Date:"])
        add(DF.MANUFACTURE_DATE.value, [f"{dpref} {mo}/{yr}"])
        add(DF.PACKING_DATE.value, [f"{rng.choice(['Pkd Date:', 'Packed on:', 'Date of Packing:', 'Pkd:'])} {mo}/{yr}"])
        add(DF.IMPORT_DATE.value, [f"{rng.choice(['Date of Import:', 'Import Date:'])} {mo}/{yr}"])

        bb = rng.choice([
            f"Best Before: {rng.randint(6, 24)} months from date of packaging",
            f"Best Before: {mo}/{yr + 1}",
            f"Use By: {mo}/{yr + 1}",
            f"Expiry Date: {mo}/{yr + 1}",
            f"Best before {rng.randint(3, 18)} months from mfg",
        ])
        add(DF.BEST_BEFORE.value, [bb])

        b = rng.choice(brands).lower().replace(" ", "")
        phone = f"1800-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        add(DF.CONSUMER_CARE.value, [
            f"{rng.choice(['Consumer Care:', 'Customer Care:', 'Helpline:'])} care@{b}.in | {phone}",
            f"For feedback contact: support@{b}.com, {phone}",
        ])

        country = rng.choice(["India", "Switzerland", "Germany", "Japan", "USA", "Italy", "Thailand"])
        add(DF.COUNTRY_OF_ORIGIN.value, [
            f"{rng.choice(['Country of Origin:', 'Made in', 'Origin:', 'Product of'])} {country}",
        ])

        add(DF.GENERIC_NAME.value, [f"{rng.choice(['Generic Name:', 'Commodity:', 'Product Name:'])} {rng.choice(generics)}"])
        add(DF.BRAND_NAME.value, [f"Brand: {rng.choice(brands)}", f"Brand Name: {rng.choice(brands)}"])

        # Hard negatives: nutrition tables, serving sizes, ingredients, bare prefixes, barcodes.
        add(NONE_LABEL, [
            "(inclusive of all taxes)",
            "SYNTHETIC DEMO LABEL - NOT A REAL PRODUCT",
            "Ingredients: Rice flour, corn, edible vegetable oil, spices, salt",
            "INGREDIENTS: Wheat flour (Atta) 55.53%, Sugar, Refined palm oil",
            "Nutrition Information per 100 g: Energy 512 kcal, Protein 6 g",
            f"Serving Size: {rng.choice(['13.6 g', '20 g', '30 ml', '15 g'])}",
            f"Energy {rng.randint(120, 550)} kcal | Total Fat {rng.randint(1, 30)} g",
            f"Carbohydrates {rng.randint(10, 80)} g | Added Sugar {rng.randint(0, 40)} g",
            f"Protein {rng.randint(1, 25)} g | Sodium {rng.randint(10, 800)} mg",
            "Store in a cool and dry place",
            "STORAGE CONDITIONS: STORE IN A COOL, DRY PLACE",
            "Keep away from direct sunlight. Store in airtight container.",
            "For external use only. Keep out of reach of children",
            "FSSAI Lic. No. 10012022000123",
            "fssai",
            "BRAND",
            "LOT No.",
            "PKD.:",
            "MARKETED BY:",
            "Use By:",
            "Contact Information",
            "Item Type Name",
            "Unit No. 2001, 20th Floor, Tower B",
            "For brand owner's address, please scan the QR code",
            "MADE WITH THE WORLD'S FINEST INGREDIENTS",
            "CHOCOLATE",
            "EXTRA",
            "BISCUIT",
            "WITH",
            "CREME",
            "Batch No: B2603A",
            "12.5% EXTRA",
            "NUTRITIONAL INFORMATION",
            "Item Form",
            "Product Details",
        ])

    return texts, labels


def train_field_retriever(save_path: Path = FIELD_MODEL_PATH) -> dict:
    """Train the upgraded char+word TF-IDF + LogisticRegression field retriever."""
    texts, labels = _build_field_training_corpus()
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    features = FeatureUnion([
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                max_features=25000,
                sublinear_tf=True,
            ),
        ),
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                max_features=12000,
                sublinear_tf=True,
            ),
        ),
    ])

    pipeline = Pipeline([
        ("features", features),
        (
            "clf",
            LogisticRegression(
                max_iter=1500,
                C=8.0,
                random_state=42,
            ),
        ),
    ])
    logger.info("Training custom Field Retriever on %d label lines...", len(X_train))
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    val_acc = float(pipeline.score(X_val, y_val))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
    logger.info(
        "Custom Field Retriever validation accuracy: %.2f%% (macro-F1: %.2f%%)",
        val_acc * 100.0,
        macro_f1 * 100.0,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path, compress=3)
    logger.info("Saved Field Retriever model to %s (%.2f MB)", save_path, save_path.stat().st_size / 1e6)

    return {
        "model": "TF-IDF (char+word) + LogisticRegression",
        "num_samples": len(texts),
        "num_classes": len(set(labels)),
        "val_accuracy": round(val_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            k: {
                "precision": round(float(v["precision"]), 4),
                "recall": round(float(v["recall"]), 4),
                "f1": round(float(v["f1-score"]), 4),
                "support": int(v["support"]),
            }
            for k, v in report.items()
            if isinstance(v, dict) and k not in {"macro avg", "weighted avg"}
        },
    }


def main() -> None:
    char_metrics = train_char_ocr()
    field_metrics = train_field_retriever()
    summary = {
        "char_ocr": char_metrics,
        "field_retriever": field_metrics,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Training complete. CNN Char OCR acc: %.2f%% (F1 %.2f%%) | Field Retriever acc: %.2f%% (F1 %.2f%%)",
        char_metrics["val_accuracy"] * 100.0,
        char_metrics["macro_f1"] * 100.0,
        field_metrics["val_accuracy"] * 100.0,
        field_metrics["macro_f1"] * 100.0,
    )


if __name__ == "__main__":
    main()
