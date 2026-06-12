import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.gridspec import GridSpec
from datetime import date

results_dir = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results"
report_path = r"C:\Users\Sruti Sivashankar\OneDrive\Desktop\oral_cancer_ai\results\project_report.pdf"

from matplotlib.backends.backend_pdf import PdfPages

with PdfPages(report_path) as pdf:

    # ── PAGE 1: Title Page ─────────────────────────────
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#0a0f1e')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#0a0f1e')
    ax.axis('off')

    ax.text(0.5, 0.82, 'OralGuard AI', fontsize=42, fontweight='bold',
            color='#00d4ff', ha='center', va='center', transform=ax.transAxes)
    ax.text(0.5, 0.70, 'Multimodal Oral Cancer Risk Stratification\nUsing Smartphone Images and Areca Nut–Inclusive Behavioral Metadata',
            fontsize=16, color='white', ha='center', va='center',
            transform=ax.transAxes, linespacing=1.6)
    ax.text(0.5, 0.55, 'A Cross-Population Explainable AI Study',
            fontsize=13, color='#7c3aed', ha='center', va='center',
            transform=ax.transAxes, style='italic')

    # Stats row
    stats = [('2,469', 'Images'), ('92%', 'Image Accuracy'),
             ('88.9%', 'Multimodal Acc.'), ('99%', 'OC Detection')]
    for i, (val, label) in enumerate(stats):
        x = 0.15 + i * 0.23
        ax.text(x, 0.36, val, fontsize=22, fontweight='bold',
                color='#00d4ff', ha='center', transform=ax.transAxes)
        ax.text(x, 0.29, label, fontsize=10, color='#6b7fa3',
                ha='center', transform=ax.transAxes)

    ax.text(0.5, 0.18, f'Sruti Sivashankar  ·  {date.today().strftime("%B %Y")}',
            fontsize=12, color='#6b7fa3', ha='center', transform=ax.transAxes)
    ax.text(0.5, 0.12, 'Dataset: SMART-OM (Figshare DOI: 10.6084/m9.figshare.31341790)',
            fontsize=10, color='#6b7fa3', ha='center', transform=ax.transAxes)

    pdf.savefig(fig, facecolor='#0a0f1e')
    plt.close()

    # ── PAGE 2: Dataset Overview ───────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#111827')
    fig.suptitle('Dataset Overview — SMART-OM', fontsize=18,
                 fontweight='bold', color='white', y=0.95)

    for ax in axes:
        ax.set_facecolor('#1a2235')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e2d45')

    # Class distribution bar chart
    classes = ['Normal', 'Variations', 'OPMD', 'OC']
    counts  = [2145, 179, 125, 20]
    colors  = ['#22c55e', '#f59e0b', '#f97316', '#ef4444']
    bars = axes[0].bar(classes, counts, color=colors, width=0.5, edgecolor='none')
    axes[0].set_title('Original Class Distribution', color='white', pad=12)
    axes[0].set_ylabel('Number of Images', color='#6b7fa3')
    axes[0].set_xlabel('Class', color='#6b7fa3')
    for bar, count in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                     str(count), ha='center', color='white', fontsize=11, fontweight='bold')

    # After augmentation pie
    aug_counts = [2145, 500, 500, 500]
    wedges, texts, autotexts = axes[1].pie(
        aug_counts, labels=classes, colors=colors,
        autopct='%1.1f%%', startangle=90,
        textprops={'color': 'white', 'fontsize': 10}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(9)
    axes[1].set_title('After Augmentation (Total: 3,645)', color='white', pad=12)

    plt.tight_layout()
    pdf.savefig(fig, facecolor='#111827')
    plt.close()

    # ── PAGE 3: Model Performance ──────────────────────
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#111827')
    fig.suptitle('Model Performance Comparison', fontsize=18,
                 fontweight='bold', color='white', y=0.95)

    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Accuracy comparison
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor('#1a2235')
    for spine in ax1.spines.values(): spine.set_edgecolor('#1e2d45')
    models   = ['Image-Only\n(MobileNetV2)', 'Multimodal\n(Image + Metadata)']
    accs     = [92.0, 88.9]
    bar_cols = ['#00d4ff', '#7c3aed']
    b = ax1.bar(models, accs, color=bar_cols, width=0.4, edgecolor='none')
    ax1.set_ylim(80, 100)
    ax1.set_ylabel('Validation Accuracy (%)', color='#6b7fa3')
    ax1.set_title('Overall Accuracy', color='white', pad=10)
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values(): spine.set_edgecolor('#1e2d45')
    for bar, acc in zip(b, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{acc}%', ha='center', color='white', fontsize=13, fontweight='bold')

    # Per-class metrics
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor('#1a2235')
    metrics = {'Normal': 0.96, 'Variations': 0.74, 'OPMD': 0.89, 'OC': 0.99}
    y_pos   = np.arange(len(metrics))
    h = ax2.barh(list(metrics.keys()), list(metrics.values()),
                 color=['#22c55e','#f59e0b','#f97316','#ef4444'], edgecolor='none')
    ax2.set_xlim(0, 1.15)
    ax2.set_title('Per-Class Precision\n(Image Model)', color='white', pad=10)
    ax2.tick_params(colors='white')
    for spine in ax2.spines.values(): spine.set_edgecolor('#1e2d45')
    for bar, val in zip(h, metrics.values()):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                 f'{val*100:.0f}%', va='center', color='white', fontsize=10)

    # Key metrics table
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor('#1a2235')
    ax3.axis('off')
    table_data = [
        ['Metric', 'Image-Only Model', 'Multimodal Model'],
        ['Overall Accuracy', '92%', '88.9%'],
        ['Normal Precision', '96%', '93%'],
        ['OC Precision', '99%', '100%'],
        ['OPMD Precision', '89%', '57%'],
        ['Explainability', 'Grad-CAM ✓', 'Grad-CAM ✓'],
        ['Inputs', 'Image only', 'Image + Age + Sex + Habits'],
    ]
    tbl = ax3.table(cellText=table_data[1:], colLabels=table_data[0],
                    cellLoc='center', loc='center',
                    bbox=[0.05, 0.05, 0.9, 0.9])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor('#0a0f1e' if r == 0 else '#1a2235')
        cell.set_text_props(color='white' if r > 0 else '#00d4ff',
                            fontweight='bold' if r == 0 else 'normal')
        cell.set_edgecolor('#1e2d45')
    ax3.set_title('Summary Table', color='white', pad=10)

    pdf.savefig(fig, facecolor='#111827')
    plt.close()

    # ── PAGE 4: Methodology ────────────────────────────
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#111827')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#111827')
    ax.axis('off')
    fig.suptitle('System Architecture & Methodology', fontsize=18,
                 fontweight='bold', color='white', y=0.97)

    steps = [
        ('📱', 'Smartphone\nImage', 0.08),
        ('⚙️', 'Preprocessing\n224×224px', 0.24),
        ('🧠', 'MobileNetV2\nTransfer Learning', 0.42),
        ('🔀', 'Metadata\nFusion', 0.58),
        ('📊', 'Risk\nClassification', 0.74),
        ('🔥', 'Grad-CAM\nExplainability', 0.90),
    ]

    for icon, label, x in steps:
        ax.text(x, 0.72, icon, fontsize=28, ha='center', transform=ax.transAxes)
        rect = mpatches.FancyBboxPatch((x-0.07, 0.52), 0.14, 0.14,
                                        boxstyle="round,pad=0.01",
                                        facecolor='#1a2235', edgecolor='#00d4ff',
                                        linewidth=1.5, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x, 0.59, label, fontsize=8, ha='center', va='center',
                color='white', transform=ax.transAxes, linespacing=1.4)
        if x < 0.90:
            ax.annotate('', xy=(x+0.09, 0.59), xytext=(x+0.15, 0.59),
                        xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', color='#00d4ff', lw=1.5))

    # Classes
    class_info = [
        ('Normal', '#22c55e', 'No malignancy\ndetected', '2,145 images'),
        ('Variations', '#f59e0b', 'Minor tissue\nvariations', '179 images'),
        ('OPMD', '#f97316', 'Potentially\nmalignant disorder', '125 images'),
        ('OC', '#ef4444', 'Oral cancer\nindicators', '20 images'),
    ]
    ax.text(0.5, 0.44, 'Output Classes', fontsize=13, fontweight='bold',
            color='white', ha='center', transform=ax.transAxes)
    for i, (cls, color, desc, count) in enumerate(class_info):
        x = 0.12 + i * 0.25
        rect = mpatches.FancyBboxPatch((x-0.10, 0.12), 0.20, 0.26,
                                        boxstyle="round,pad=0.01",
                                        facecolor='#1a2235', edgecolor=color,
                                        linewidth=2, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x, 0.35, cls, fontsize=12, fontweight='bold', color=color,
                ha='center', transform=ax.transAxes)
        ax.text(x, 0.26, desc, fontsize=9, color='white', ha='center',
                transform=ax.transAxes, linespacing=1.4)
        ax.text(x, 0.17, count, fontsize=9, color='#6b7fa3', ha='center',
                transform=ax.transAxes)

    # Metadata inputs
    ax.text(0.5, 0.08, 'Behavioral Metadata: Age · Sex · Smoking · Chewing · Areca Nut · Alcohol',
            fontsize=11, color='#7c3aed', ha='center', transform=ax.transAxes,
            style='italic')

    pdf.savefig(fig, facecolor='#111827')
    plt.close()

print(f"✅ Report saved to: {report_path}")
print("✅ Open the PDF from your results folder!")