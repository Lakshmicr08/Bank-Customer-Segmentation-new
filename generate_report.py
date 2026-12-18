"""Write docs/Project_Report.md from the saved results (run after training)."""
from src import config, report, storage

res = storage.load_results() if storage.artifacts_exist() else None
if res is None:
    print("No trained model found - the report will contain placeholders. Train first for real numbers.")
out = config.ROOT / "docs" / "Project_Report.md"
out.parent.mkdir(exist_ok=True)
out.write_text(report.build_report(res), encoding="utf-8")
print("Report written to", out)
