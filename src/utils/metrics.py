"""
Metrics computation and visualization utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


def compute_metrics(y_true, y_pred, y_prob=None, pos_label=0):
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probability of the positive class (for ROC-AUC)
        pos_label: Positive class. 0 = fake (ImageFolder alphabetical order), so
                   precision/recall describe how well fakes are detected.

    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        'recall': recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
    }

    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(np.asarray(y_true) == pos_label, y_prob)

    return metrics


def print_classification_report(y_true, y_pred, class_names=None):
    """Print detailed classification report."""
    if class_names is None:
        class_names = ['fake', 'real']  # Match ImageFolder alphabetical order
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\nClassification Report:")
    print("=" * 60)
    print(report)
    return report


def plot_confusion_matrix(y_true, y_pred, class_names=['Fake', 'Real'],
                          save_path=None, title='Confusion Matrix'):
    """
    Plot and optionally save confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the figure
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
    
    plt.close()
    return cm


def plot_roc_curve(y_true, y_prob, save_path=None, title='ROC Curve', pos_label=0):
    """
    Plot and optionally save ROC curve.

    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities for positive class
        save_path: Path to save the figure
        title: Plot title
        pos_label: Positive class (0 = fake)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, pos_label=pos_label)
    auc_score = roc_auc_score(np.asarray(y_true) == pos_label, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
    
    plt.close()
    return auc_score


def plot_training_history(history, save_path=None):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        history: Dictionary with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)  # same numbering as the training log
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], label='Train Accuracy', color='blue')
    axes[1].plot(epochs, history['val_acc'], label='Val Accuracy', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    
    plt.close()
