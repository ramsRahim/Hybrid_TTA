from collections import defaultdict
from copy import deepcopy
from prettytable import PrettyTable
import torch
import numpy as np


class ClassWiseResultProcessor:
    def __init__(self, label2name: dict, class_names: list = None):
        self.num_class = len(label2name.keys())
        self.label2name = deepcopy(label2name)
        self.class_names = class_names if class_names else [f"Class_{i}" for i in range(100)]  # Default for CIFAR-100
        
        # Domain-wise results (existing functionality)
        self.acc_per_domain = defaultdict(int)
        self.count_per_domain = defaultdict(int)
        self.result_per_domain = defaultdict(float)
        self.all_accurate = []
        
        # NEW: Class-wise results
        self.acc_per_class = defaultdict(int)
        self.count_per_class = defaultdict(int)
        self.result_per_class = defaultdict(float)
        
        # NEW: Domain-Class combined results
        self.acc_per_domain_class = defaultdict(lambda: defaultdict(int))
        self.count_per_domain_class = defaultdict(lambda: defaultdict(int))
        self.result_per_domain_class = defaultdict(lambda: defaultdict(float))
        
        for i in range(self.num_class):
            self.acc_per_domain[i] = 0
            self.count_per_domain[i] = 0

    def process(self, accurate, label, domain):
        """Enhanced process method that tracks both domain and class performance"""
        if isinstance(accurate, torch.Tensor):
            accurate = accurate.long().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.cpu().numpy()
        if isinstance(domain, torch.Tensor):
            domain = domain.cpu().numpy()

        for acc, lbl, dom in zip(accurate, label, domain):
            # Original domain tracking
            self.count_per_domain[dom] += 1
            self.acc_per_domain[dom] += acc
            self.all_accurate.append(acc)
            
            # NEW: Class tracking
            self.count_per_class[lbl] += 1
            self.acc_per_class[lbl] += acc
            
            # NEW: Domain-Class combined tracking
            self.count_per_domain_class[dom][lbl] += 1
            self.acc_per_domain_class[dom][lbl] += acc

    def calculate(self):
        # Original domain calculations
        for c in range(self.num_class):
            self.result_per_domain[c] = self.acc_per_domain[c] / self.count_per_domain[c] if self.count_per_domain[c] > 0 else 0.0
        
        # NEW: Class calculations
        for c in range(len(self.class_names)):
            self.result_per_class[c] = self.acc_per_class[c] / self.count_per_class[c] if self.count_per_class[c] > 0 else 0.0
        
        # NEW: Domain-Class combined calculations
        for dom in self.acc_per_domain_class:
            for cls in self.acc_per_domain_class[dom]:
                count = self.count_per_domain_class[dom][cls]
                self.result_per_domain_class[dom][cls] = self.acc_per_domain_class[dom][cls] / count if count > 0 else 0.0

    def info(self, show_class_wise=True, show_detailed=False):
        """Enhanced info method with class-wise and detailed breakdowns"""
        # Original domain-wise table
        t = PrettyTable(["Corruption", "Accuracy", "Error Rate"])
        for c in range(self.num_class):
            if c not in self.label2name.keys():
                continue
            t.add_row([self.label2name[c], f"{self.result_per_domain[c] * 100:.2f}", f"{(1 - self.result_per_domain[c]) * 100:.2f}"])
        
        # Total average
        avg = sum(self.all_accurate) / len(self.all_accurate)
        t.add_row(["Total Avg", f"{avg * 100:.2f}", f"{(1 - avg) * 100:.2f}"])

        per_domain_err = [f"{(1 - self.result_per_domain[c]) * 100:.2f}" for c in range(self.num_class)]
        summary = '\t'.join(per_domain_err)
        
        info_str = f"{t} \n"
        info_str += "You should better calculate the per-class average by yourself!\n"
        info_str += f"summary: {summary}\n\n"

        # NEW: Class-wise performance table
        if show_class_wise:
            class_table = PrettyTable(["Class", "Accuracy", "Error Rate", "Count"])
            total_class_acc = 0
            valid_classes = 0
            
            for c in range(len(self.class_names)):
                if self.count_per_class[c] > 0:
                    acc = self.result_per_class[c]
                    class_table.add_row([
                        self.class_names[c][:20],  # Truncate long class names
                        f"{acc * 100:.2f}",
                        f"{(1 - acc) * 100:.2f}",
                        self.count_per_class[c]
                    ])
                    total_class_acc += acc
                    valid_classes += 1
            
            if valid_classes > 0:
                avg_class_acc = total_class_acc / valid_classes
                class_table.add_row([
                    "Class Average",
                    f"{avg_class_acc * 100:.2f}",
                    f"{(1 - avg_class_acc) * 100:.2f}",
                    sum(self.count_per_class.values())
                ])
            
            info_str += f"Class-wise Performance:\n{class_table}\n\n"

        # NEW: Detailed breakdown (optional)
        if show_detailed:
            info_str += "Detailed Breakdown by Corruption and Class:\n"
            for dom_id in range(self.num_class):
                if dom_id in self.label2name:
                    corruption_name = self.label2name[dom_id]
                    info_str += f"\n{corruption_name}:\n"
                    
                    detailed_table = PrettyTable(["Class", "Accuracy", "Count"])
                    for cls_id in range(len(self.class_names)):
                        if self.count_per_domain_class[dom_id][cls_id] > 0:
                            acc = self.result_per_domain_class[dom_id][cls_id]
                            detailed_table.add_row([
                                self.class_names[cls_id][:15],
                                f"{acc * 100:.2f}",
                                self.count_per_domain_class[dom_id][cls_id]
                            ])
                    info_str += f"{detailed_table}\n"

        return info_str

    def cumulative_acc(self):
        return sum(self.all_accurate) / len(self.all_accurate)

    def get_class_wise_summary(self):
        """Get a summary of class-wise performance"""
        class_summary = {}
        for c in range(len(self.class_names)):
            if self.count_per_class[c] > 0:
                class_summary[self.class_names[c]] = {
                    'accuracy': self.result_per_class[c],
                    'error_rate': 1 - self.result_per_class[c],
                    'count': self.count_per_class[c]
                }
        return class_summary