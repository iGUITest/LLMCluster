from itertools import combinations
from typing import Set, Tuple

import evaluate
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from utils import *


class ClusterEval:
    def __init__(self, reports_root: str):
        self.base_path = reports_root
        self.Precision = []
        self.Recall = []
        self.F_measure = []
        self.Purity = []
        self.ARI = []
        self.NMI = []

    def refresh(self):
        self.Precision.clear()
        self.Recall.clear()
        self.F_measure.clear()
        self.Purity.clear()
        self.ARI.clear()
        self.NMI.clear()

    def print_metrics(self):
        print("==========================================")
        print(f"Precision:\t{sum(self.Precision) / len(self.Precision):.4f}")
        print(f"Recall:\t\t{sum(self.Recall) / len(self.Recall):.4f}")
        print(f"F-measure:\t{sum(self.F_measure) / len(self.F_measure):.4f}")
        print(f"Purity:\t\t{sum(self.Purity) / len(self.Purity):.4f}")
        print(f"ARI:\t\t{sum(self.ARI) / len(self.ARI):.4f}")
        print(f"NMI:\t\t{sum(self.NMI) / len(self.NMI):.4f}")
        print("==========================================")

    def save_metrics(self, precision: float, recall: float,
                     f_measure: float, purity: float, ari: float, nmi: float):
        self.Precision.append(precision)
        self.Recall.append(recall)
        self.F_measure.append(f_measure)
        self.Purity.append(purity)
        self.ARI.append(ari)
        self.NMI.append(nmi)

    def evaluate_clustering(self, obj: Dict[str, List[Tuple[int]]]) -> Tuple:
        self.refresh()
        for app, clusters in obj.items():
            precision, recall, f_measure, purity, ari, nmi = self.calculate_metrics(app=int(app), clusters_pred=clusters)
            self.save_metrics(precision, recall, f_measure, purity, ari, nmi)
        self.print_metrics()
        return self.Precision, self.Recall, self.F_measure, self.Purity, self.ARI, self.NMI
       
    @staticmethod 
    def evaluate_summaries(app: int):
        text_pred, text_ref = None, None
        with open(f"response/app{app}-summary.txt", "r") as f:
            text_pred = f.read().strip()
        with open(f"reports/summaries-ref.txt", "r") as f:
            summaries = f.read().strip().split("\n\n")
            for summary in summaries:
                if summary.strip().startswith(f"app{app}"):
                    text_ref = summary.strip(f"app{app}").strip()
                    break
        if text_pred is None or text_ref is None:
            print("Fail to load summaries.")
        else:
            bertscore = evaluate.load("bertscore")
            results = bertscore.compute(
                predictions=[text_pred], references=[text_ref],
                lang="en", model_type="distilbert-base-uncased",
            )
            print("==========================================")
            print(results)
            print("==========================================")

    @staticmethod
    def pairs_from_clusters(clusters) -> Set:
        pairs = set()
        for cluster in clusters:
            for pair in combinations(cluster, 2):
                pairs.add(frozenset(pair))
        return pairs

    @staticmethod
    def convert_clusters_to_labels(clusters):
        cluster_labels = []
        for i, cluster in enumerate(clusters):
            for item in cluster:
                cluster_labels.append((item, i))
        cluster_labels.sort(key=lambda x: x[0])
        y_cluster = [label for _, label in cluster_labels]
        return y_cluster

    def calculate_metrics(self, app: int, clusters_pred: List[Tuple[int]]):
        clusters_true = self.clusters_from_reports(app=app)
        pred_pairs = self.pairs_from_clusters(clusters_pred)
        true_pairs = self.pairs_from_clusters(clusters_true)

        TP = len(pred_pairs & true_pairs)
        FP = len(pred_pairs - true_pairs)
        FN = len(true_pairs - pred_pairs)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f_measure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        total_items = sum(len(cluster) for cluster in clusters_pred)
        purity_sum = 0
        for cluster in clusters_pred:
            max_intersection = max(len(set(cluster) & set(true_cluster)) for true_cluster in clusters_true)
            purity_sum += max_intersection
        purity = purity_sum / total_items if total_items > 0 else 0

        pred_labels = self.convert_clusters_to_labels(clusters_pred)
        true_labels = self.convert_clusters_to_labels(clusters_true)
        ari = adjusted_rand_score(true_labels, pred_labels)
        nmi = normalized_mutual_info_score(true_labels, pred_labels)

        return precision, recall, f_measure, purity, ari, nmi

    def clusters_from_reports(self, app: int) -> List[Tuple[int]]:
        clusters, clusters_dict = [], {}
        reports = load_reports(f"{self.base_path}/app{app}.csv")
        for i, report in enumerate(reports):
            cls_id = report["bug_type"]
            if cls_id not in clusters_dict.keys():
                clusters_dict[cls_id] = []
            clusters_dict[cls_id].append(i + 1)
        for _, cluster in clusters_dict.items():
            clusters.append(tuple(cluster))
        return clusters
