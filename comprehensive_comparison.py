import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
data = np.load('results/baseline_results.npy', allow_pickle=True).item()
summary = data['summary']

models_to_plot = {k: v for k, v in summary.items() if k != 'CNN-BiLSTM'}

model_names = list(models_to_plot.keys())
accuracy = [models_to_plot[m]["accuracy_mean"] * 100 for m in model_names]
precision = [models_to_plot[m]["precision_macro_mean"] * 100 for m in model_names]
recall = [models_to_plot[m]["recall_macro_mean"] * 100 for m in model_names]
f1 = [models_to_plot[m]["f1_macro_mean"] * 100 for m in model_names]


x = np.arange(len(model_names))
width = 0.2

fig, ax = plt.subplots(figsize=(18, 10))


bars1 = ax.bar(x - 1.5*width, accuracy, width, label='Accuracy', color='#2E86AB', alpha=0.9, edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x - 0.5*width, precision, width, label='Precision', color='#A23B72', alpha=0.9, edgecolor='black', linewidth=1.2)
bars3 = ax.bar(x + 0.5*width, recall, width, label='Recall', color='#F18F01', alpha=0.9, edgecolor='black', linewidth=1.2)
bars4 = ax.bar(x + 1.5*width, f1, width, label='F1-Score', color='#C73E1D', alpha=0.9, edgecolor='black', linewidth=1.2)

def annotate_bars(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=9, fontweight='bold', rotation=0)

annotate_bars(bars1)
annotate_bars(bars2)
annotate_bars(bars3)
annotate_bars(bars4)


ax.set_xlabel('Models', fontsize=16, fontweight='bold')
ax.set_ylabel('Performance (%)', fontsize=16, fontweight='bold')
ax.set_title('Model Performance Comparison - All Metrics', 
             fontsize=18, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=14, framealpha=0.95, edgecolor='black', fancybox=True, shadow=True)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.4, linestyle='--', linewidth=1)
ax.axhline(y=100, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Perfect Score')

ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('white')

for spine in ax.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.5)

plt.tight_layout()

def main():
    ax4 = plt.subplot(2, 3, 4)
    scatter = ax4.scatter(precision, recall, s=[p*2 for p in params], c=colors, alpha=0.7, 
                         edgecolors='black', linewidth=2)
    
    for i, name in enumerate(model_names):
        ax4.annotate(name, (precision[i], recall[i]), 
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold')
    
    ax4.set_xlabel('Precision (%)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Recall (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Precision vs Recall (bubble size = parameters)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.set_xlim(75, 100)
    ax4.set_ylim(75, 100)
    ax4.plot([75, 100], [75, 100], 'k--', alpha=0.3, linewidth=1)
    
    
    ax5 = plt.subplot(2, 3, 5)
    bars = ax5.bar(range(len(model_names)), params, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax5.set_ylabel('Parameters (K)', fontsize=11, fontweight='bold')
    ax5.set_title('Model Size Comparison', fontsize=12, fontweight='bold')
    ax5.set_xticks(range(len(model_names)))
    ax5.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
def main():
    output_path = Path('results/comprehensive_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'{"COMPREHENSIVE MODEL COMPARISON":^100}')
    print(f'Single comprehensive comparison plot saved to: {output_path}')
    print(f'\n{"Model":<15} {"Accuracy":>12} {"Precision":>12} {"Recall":>12} {"F1-Score":>12}')
    print('-'*100)
    for i, name in enumerate(model_names):
        print(f'{name:<15} {accuracy[i]:>11.2f}% {precision[i]:>11.2f}% {recall[i]:>11.2f}% {f1[i]:>11.2f}%')


if __name__ == "__main__":
    main()
