from typing import Any, Dict, List


def load_reports(report_path: str) -> List[Dict[str, Any]]:
    reports = []
    try:
        with open(report_path, mode="r", encoding="utf-8") as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                items = line.strip().split(",")
                index, image_url, bug_type = items[0], items[-2], items[-1]
                description = ",".join(items[1:-2])
                reports.append({
                    "index": index,
                    "description": description,
                    "img_url": image_url,
                    "bug_type": bug_type,
                })
        return reports
    except FileNotFoundError as err:
        print(f"FileNotFound error occurred: {err}")
