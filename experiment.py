"""Run the house-price experiment with Python's standard library."""

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42
RATE = 0.18
STEPS = 25
QUERY = 98


@dataclass(frozen=True)
class Sale:
    area: int
    price: float


@dataclass(frozen=True)
class Model:
    center: float
    scale: float
    weight: float
    bias: float

    def predict(self, area):
        return (self.weight * (area - self.center) / self.scale + self.bias) * 100

    @property
    def slope(self):
        return self.weight * 100 / self.scale


def make_sales():
    rng = random.Random(SEED)
    areas = rng.sample(range(50, 171), 70)
    sales = [Sale(area, round(35 + 2.05 * area + rng.gauss(0, 8), 2)) for area in areas]
    return sales[:56], sales[56:]


def fit(sales):
    center = mean(row.area for row in sales)
    scale = pstdev(row.area for row in sales)
    inputs = [(row.area - center) / scale for row in sales]
    targets = [row.price / 100 for row in sales]
    weight = bias = 0.0
    history = []
    for step in range(STEPS + 1):
        errors = [weight * x + bias - y for x, y in zip(inputs, targets)]
        history.append(mean(error ** 2 for error in errors))
        if step < STEPS:
            weight -= RATE * mean(error * x for error, x in zip(errors, inputs))
            bias -= RATE * mean(errors)
    return Model(center, scale, weight, bias), history


def evaluate(model, test):
    predictions = [model.predict(row.area) for row in test]
    squared_errors = [(row.price - prediction) ** 2 for row, prediction in zip(test, predictions)]
    reference = mean(row.price for row in test)
    total_variation = sum((row.price - reference) ** 2 for row in test)
    return {
        "test_mse": mean(squared_errors),
        "test_r2": 1 - sum(squared_errors) / total_variation,
        "slope": model.slope,
        "price_98": model.predict(QUERY),
    }


def write_chart(test, clean, corrupted, changed, models):
    """Draw the training data, held-out data, and fitted models."""
    def x(area):
        return 66 + (area - 45) * 5.2

    def y(price):
        return 320 - price * 0.41

    parts = ['<svg viewBox="0 0 780 378" role="img" aria-label="面积、房价与三条拟合直线">']
    for price in range(0, 701, 100):
        parts.append(f'<path d="M66 {y(price)}H716" stroke="#dbe5ed"/>'
                     f'<text x="55" y="{y(price) + 5}" text-anchor="end">{price}</text>')
    for area in range(50, 171, 20):
        parts.append(f'<text x="{x(area)}" y="344" text-anchor="middle">{area}</text>')
    parts.append('<path d="M66 30V320H716" fill="none" stroke="#5b7084"/>'
                 '<text x="67" y="22">房价（万元）</text>'
                 '<text x="713" y="368" text-anchor="end">建筑面积（㎡）</text>')
    for row in clean:
        parts.append(f'<circle cx="{x(row.area)}" cy="{y(row.price)}" r="3.2" fill="#8babc1"/>')
    for row in test:
        parts.append(f'<circle cx="{x(row.area)}" cy="{y(row.price)}" r="4.5" fill="white" '
                     'stroke="#233f54" stroke-width="1.5"/>')
    for row in corrupted:
        if row.area in changed:
            parts.append(f'<circle cx="{x(row.area)}" cy="{y(row.price)}" r="6" fill="#bf452d"/>')
    styles = [("#265db0", ""), ("#bf452d", ""), ("#06836c", 'stroke-dasharray="8 5"')]
    for model, (color, dash) in zip(models, styles):
        parts.append(f'<line x1="{x(49)}" y1="{y(model.predict(49))}" x2="{x(170)}" '
                     f'y2="{y(model.predict(170))}" stroke="{color}" stroke-width="2.7" {dash}/>')
    return "".join(parts) + "</svg>"


def write_dashboard(chart, metrics):
    rows = "".join(
        f"<tr><th>{label}</th><td>{row['n_train']}</td><td>{row['test_mse']:.2f}</td>"
        f"<td>{row['test_r2']:.4f}</td><td>{row['slope']:.3f}</td><td>{row['price_98']:.2f}</td></tr>"
        for label, row in metrics.items()
    )
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    (RESULTS / "dashboard.html").write_text(
        template.replace("{{CHART}}", chart).replace("{{ROWS}}", rows), encoding="utf-8"
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    clean, test = make_sales()
    changed = {row.area for row in sorted(clean, key=lambda row: row.area)[-2:]}
    corrupted = [
        Sale(row.area, round(row.price + 240, 2)) if row.area in changed else row for row in clean
    ]
    filtered = [row for row in corrupted if row.area not in changed]
    with (RESULTS / "sales.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "area_m2", "original_price_wan", "observed_price_wan", "marked_error"])
        for original, observed in zip(clean, corrupted):
            writer.writerow(["train", original.area, original.price, observed.price, int(original.area in changed)])
        for row in test:
            writer.writerow(["test", row.area, row.price, row.price, 0])

    groups = {"原始训练集": clean, "保留录入错误": corrupted, "排除标记错误": filtered}
    metrics, models = {}, []
    for label, training in groups.items():
        model, history = fit(training)
        models.append(model)
        row = {"n_train": len(training), "train_mse": history, **evaluate(model, test)}
        metrics[label] = row
        print(f"{label}  n={len(training)}  MSE={row['test_mse']:.2f}  "
              f"R²={row['test_r2']:.4f}  slope={row['slope']:.3f}  98㎡={row['price_98']:.2f}万元")
    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_dashboard(write_chart(test, clean, corrupted, changed, models), metrics)
    print(f"结果目录  {RESULTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
