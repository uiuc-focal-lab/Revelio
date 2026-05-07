import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from statsmodels.stats.proportion import proportion_confint

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_results(file_path):
    """Load results from JSON file and return correct_count and total_queries"""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data.get('correct_count', 0), data.get('total_queries', 0)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return 0, 0

def get_accuracy(correct_count, total_queries):
    """Calculate accuracy percentage"""
    return (correct_count / total_queries * 100) if total_queries > 0 else 0

def get_confidence_interval(correct_count, total_queries, alpha=0.05):
    """Calculate confidence interval using beta method"""
    if total_queries == 0:
        return 0, 0
    try:
        ci_lower, ci_upper = proportion_confint(correct_count, total_queries, alpha=alpha, method="beta")
        return ci_lower * 100, ci_upper * 100  # Convert to percentage
    except:
        return 0, 0

# Output paths below are anchored at this script's directory (the certs/ folder).
# Run this script from anywhere; saved outputs will land alongside it.
_CERTS_DIR = Path(__file__).resolve().parent

def main():
    # Define the base directory
    base_dir = _CERTS_DIR
    
    # Define scenarios and their file patterns
    scenarios = {
        'Right Turn (SC)': 'sc',
        'Braking (CF_BRK)': 'cf_brk', 
        'Object Recognition (OBJ_RCGN)': 'obj_rcgn'
    }
    
    models = ['llava', 'qwen2_vl']
    weather_conditions = ['clearnoon', 'hardrainnoon']
    
    # Initialize data storage
    results_data = []
    
    # Load all results
    for scenario_name, scenario_code in scenarios.items():
        for model in models:
            for weather in weather_conditions:
                # Construct filename
                filename = f"{model}_{scenario_code}_responses_{weather}.json"
                file_path = base_dir / filename
                
                if file_path.exists():
                    correct_count, total_queries = load_results(file_path)
                    accuracy = get_accuracy(correct_count, total_queries)
                    ci_lower, ci_upper = get_confidence_interval(correct_count, total_queries)
                    
                    results_data.append({
                        'Scenario': scenario_name,
                        'Model': model.upper(),
                        'Weather': weather.replace('noon', ' Noon').title(),
                        'Correct': correct_count,
                        'Total': total_queries,
                        'Accuracy': accuracy,
                        'CI_Lower': ci_lower,
                        'CI_Upper': ci_upper,
                        'CI_Width': ci_upper - ci_lower
                    })
                else:
                    print(f"File not found: {file_path}")
    
    # Convert to DataFrame
    df = pd.DataFrame(results_data)
    
    # Print summary statistics
    print("=== SUMMARY STATISTICS ===")
    print(df.groupby(['Scenario', 'Model'])[['Correct', 'Total', 'Accuracy', 'CI_Lower', 'CI_Upper']].mean())
    print("\n")
    
    # Create visualizations with confidence intervals
    
    # 1. Overall Accuracy Comparison with Confidence Intervals
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
    
    # 1. Overall accuracy comparison with error bars
    scenario_avg = df.groupby(['Scenario', 'Model']).agg({
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean'
    }).unstack()
    
    scenarios_list = df['Scenario'].unique()
    x = np.arange(len(scenarios_list))
    width = 0.35
    
    for i, model in enumerate(['LLAVA', 'QWEN2_VL']):
        accuracies = scenario_avg[('Accuracy', model)].values
        ci_lower = scenario_avg[('CI_Lower', model)].values
        ci_upper = scenario_avg[('CI_Upper', model)].values
        yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
        
        bars = ax1.bar(x + i*width, accuracies, width, 
                      label=model, 
                      color=['#FF6B6B', '#4ECDC4'][i],
                      alpha=0.8,
                      yerr=yerr,
                      capsize=5)
        
        # Add value labels on bars
        for j, (bar, acc) in enumerate(zip(bars, accuracies)):
            l = ci_lower[j]
            u = ci_upper[j]
            ax1.text(bar.get_x() + bar.get_width()/2, acc + 2, 
                    f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax1.set_title('Overall Accuracy Comparison by Scenario and Model\n(with 95% Confidence Intervals)', 
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_xlabel('Scenario', fontsize=12)
    ax1.set_xticks(x + width/2)
    ax1.set_xticklabels(scenarios_list, rotation=45)
    ax1.legend(title='Model', title_fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # 2. Weather condition comparison with error bars
    weather_avg = df.groupby(['Weather', 'Model']).agg({
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean'
    }).unstack()
    
    weather_list = df['Weather'].unique()
    x = np.arange(len(weather_list))
    
    for i, model in enumerate(['LLAVA', 'QWEN2_VL']):
        accuracies = weather_avg[('Accuracy', model)].values
        ci_lower = weather_avg[('CI_Lower', model)].values
        ci_upper = weather_avg[('CI_Upper', model)].values
        yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
        
        bars = ax2.bar(x + i*width, accuracies, width, 
                      label=model, 
                      color=['#FF6B6B', '#4ECDC4'][i],
                      alpha=0.8,
                      yerr=yerr,
                      capsize=5)
        
        # Add value labels on bars
        for j, (bar, acc) in enumerate(zip(bars, accuracies)):
            l = ci_lower[j]
            u = ci_upper[j]
            ax2.text(bar.get_x() + bar.get_width()/2, acc + 2, 
                    f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax2.set_title('Accuracy by Weather Condition and Model\n(with 95% Confidence Intervals)', 
                  fontsize=14, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_xlabel('Weather Condition', fontsize=12)
    ax2.set_xticks(x + width/2)
    ax2.set_xticklabels(weather_list, rotation=45)
    ax2.legend(title='Model', title_fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    # 3. Detailed scenario breakdown with error bars
    scenario_weather = df.groupby(['Scenario', 'Weather', 'Model']).agg({
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean'
    }).unstack()
    
    # Create grouped bar chart with error bars
    scenario_weather_flat = scenario_weather.reset_index()
    x = np.arange(len(scenario_weather_flat))
    
    for i, model in enumerate(['LLAVA', 'QWEN2_VL']):
        accuracies = scenario_weather_flat[('Accuracy', model)].values
        ci_lower = scenario_weather_flat[('CI_Lower', model)].values
        ci_upper = scenario_weather_flat[('CI_Upper', model)].values
        yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
        
        bars = ax3.bar(x + i*width, accuracies, width, 
                      label=model, 
                      color=['#FF6B6B', '#4ECDC4'][i],
                      alpha=0.8,
                      yerr=yerr,
                      capsize=5)
        
        # Add value labels on bars
        for j, (bar, acc) in enumerate(zip(bars, accuracies)):
            if not pd.isna(acc):
                l = ci_lower[j]
                u = ci_upper[j]
                ax3.text(bar.get_x() + bar.get_width()/2, acc + 2, 
                        f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', fontweight='bold', fontsize=8)
    
    ax3.set_title('Accuracy by Scenario, Weather, and Model\n(with 95% Confidence Intervals)', 
                  fontsize=14, fontweight='bold')
    ax3.set_ylabel('Accuracy (%)', fontsize=12)
    ax3.set_xlabel('Scenario & Weather', fontsize=12)
    ax3.set_xticks(x + width/2)
    ax3.set_xticklabels([f"{row[0]} - {row[1]}" for _, row in scenario_weather_flat.iterrows()], 
                        rotation=45, ha='right')
    ax3.legend(title='Model', title_fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # 4. Heatmap of accuracy with confidence interval widths
    pivot_data = df.groupby(['Scenario', 'Model']).agg({
        'Accuracy': 'mean',
        'CI_Width': 'mean'
    }).unstack()
    
    # Create heatmap with accuracy values and annotate with CI width
    accuracy_pivot = pivot_data['Accuracy']
    ci_width_pivot = pivot_data['CI_Width']
    
    sns.heatmap(accuracy_pivot, annot=True, fmt='.1f', cmap='RdYlGn', ax=ax4, 
                cbar_kws={'label': 'Accuracy (%)'})
    
    # Add CI width annotations
    for i in range(len(accuracy_pivot.index)):
        for j in range(len(accuracy_pivot.columns)):
            acc = accuracy_pivot.iloc[i, j]
            ci_width = ci_width_pivot.iloc[i, j]
            if not pd.isna(acc):
                ax4.text(j + 0.5, i + 0.7, f'±{ci_width:.1f}%', 
                        ha='center', va='center', fontsize=8, color='blue')
    
    ax4.set_title('Accuracy Heatmap: Scenario vs Model\n(±95% CI Width)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Model', fontsize=12)
    ax4.set_ylabel('Scenario', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(_CERTS_DIR / 'overall_comparison_with_ci.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create detailed breakdown charts with confidence intervals
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    
    for idx, (scenario_name, scenario_code) in enumerate(scenarios.items()):
        scenario_data = df[df['Scenario'] == scenario_name]
        
        # Create grouped bar chart for this scenario with error bars
        weather_list = scenario_data['Weather'].unique()
        x = np.arange(len(weather_list))
        
        for i, model in enumerate(['LLAVA', 'QWEN2_VL']):
            model_data = scenario_data[scenario_data['Model'] == model]
            accuracies = model_data['Accuracy'].values
            ci_lower = model_data['CI_Lower'].values
            ci_upper = model_data['CI_Upper'].values
            yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
            
            bars = axes[idx].bar(x + i*width, accuracies, width, 
                               label=model, 
                               color=['#FF6B6B', '#4ECDC4'][i],
                               alpha=0.8,
                               yerr=yerr,
                               capsize=5)
            
            # Add value labels
            for j, (bar, acc) in enumerate(zip(bars, accuracies)):
                if not pd.isna(acc):
                    l = ci_lower[j]
                    u = ci_upper[j]
                    axes[idx].text(bar.get_x() + bar.get_width()/2, acc + 3, 
                                 f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', 
                                 fontweight='bold', fontsize=10)
        
        axes[idx].set_title(f'{scenario_name}\nAccuracy by Weather Condition (with 95% CI)', 
                           fontsize=14, fontweight='bold')
        axes[idx].set_ylabel('Accuracy (%)', fontsize=12)
        axes[idx].set_xlabel('Weather Condition', fontsize=12)
        axes[idx].set_xticks(x + width/2)
        axes[idx].set_xticklabels(weather_list, rotation=45)
        axes[idx].legend(title='Model', title_fontsize=12)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(_CERTS_DIR / 'scenario_breakdown_with_ci.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create summary table with confidence intervals
    print("=== DETAILED RESULTS TABLE WITH CONFIDENCE INTERVALS ===")
    summary_table = df.groupby(['Scenario', 'Model', 'Weather']).agg({
        'Correct': 'sum',
        'Total': 'sum',
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean',
        'CI_Width': 'mean'
    }).round(2)
    
    print(summary_table)
    
    # Save detailed results to CSV
    df.to_csv(_CERTS_DIR / 'detailed_results_with_ci.csv', index=False)
    print(f"\nDetailed results with confidence intervals saved to: {_CERTS_DIR / 'detailed_results_with_ci.csv'}")
    
    # Create a final summary visualization with confidence intervals
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Overall model performance comparison with error bars
    model_performance = df.groupby('Model').agg({
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean'
    }).sort_values('Accuracy', ascending=False)
    
    models_list = model_performance.index
    accuracies = model_performance['Accuracy'].values
    ci_lower = model_performance['CI_Lower'].values
    ci_upper = model_performance['CI_Upper'].values
    yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
    
    colors = ['#FF6B6B' if model == 'LLAVA' else '#4ECDC4' for model in models_list]
    bars = ax1.bar(models_list, accuracies, color=colors, alpha=0.8, 
                  yerr=yerr, capsize=10)
    ax1.set_title('Overall Model Performance\n(with 95% Confidence Intervals)', 
                  fontsize=16, fontweight='bold')
    ax1.set_ylabel('Average Accuracy (%)', fontsize=14)
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for j, (bar, acc) in enumerate(zip(bars, accuracies)):
        l = ci_lower[j]
        u = ci_upper[j]
        ax1.text(bar.get_x() + bar.get_width()/2, acc + 2, 
                f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Performance by scenario with error bars
    scenario_performance = df.groupby(['Scenario', 'Model']).agg({
        'Accuracy': 'mean',
        'CI_Lower': 'mean',
        'CI_Upper': 'mean'
    }).unstack()
    
    scenarios_list = df['Scenario'].unique()
    x = np.arange(len(scenarios_list))
    
    for i, model in enumerate(['LLAVA', 'QWEN2_VL']):
        accuracies = scenario_performance[('Accuracy', model)].values
        ci_lower = scenario_performance[('CI_Lower', model)].values
        ci_upper = scenario_performance[('CI_Upper', model)].values
        yerr = np.vstack([accuracies - ci_lower, ci_upper - accuracies])
        
        bars = ax2.bar(x + i*width, accuracies, width, 
                      label=model, 
                      color=['#FF6B6B', '#4ECDC4'][i],
                      alpha=0.8,
                      yerr=yerr,
                      capsize=5)
        
        # Add value labels
        for j, (bar, acc) in enumerate(zip(bars, accuracies)):
            if not pd.isna(acc):
                l = ci_lower[j]
                u = ci_upper[j]
                ax2.text(bar.get_x() + bar.get_width()/2, acc + 2, 
                        f'{acc:.1f}%\n[{l:.1f}%, {u:.1f}%]', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax2.set_title('Model Performance by Scenario\n(with 95% Confidence Intervals)', 
                  fontsize=16, fontweight='bold')
    ax2.set_ylabel('Average Accuracy (%)', fontsize=14)
    ax2.set_xlabel('Scenario', fontsize=14)
    ax2.set_xticks(x + width/2)
    ax2.set_xticklabels(scenarios_list, rotation=45)
    ax2.legend(title='Model', title_fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(_CERTS_DIR / 'model_summary_with_ci.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print final summary with confidence intervals
    print("\n=== FINAL SUMMARY WITH CONFIDENCE INTERVALS ===")
    llava_data = df[df['Model'] == 'LLAVA']
    qwen_data = df[df['Model'] == 'QWEN2_VL']
    
    llava_acc = llava_data['Accuracy'].mean()
    llava_ci_lower = llava_data['CI_Lower'].mean()
    llava_ci_upper = llava_data['CI_Upper'].mean()
    
    qwen_acc = qwen_data['Accuracy'].mean()
    qwen_ci_lower = qwen_data['CI_Lower'].mean()
    qwen_ci_upper = qwen_data['CI_Upper'].mean()
    
    print(f"LLAVA Overall Accuracy: {llava_acc:.2f}% (95% CI: {llava_ci_lower:.2f}% - {llava_ci_upper:.2f}%)")
    print(f"Qwen2-VL Overall Accuracy: {qwen_acc:.2f}% (95% CI: {qwen_ci_lower:.2f}% - {qwen_ci_upper:.2f}%)")
    
    best_model = model_performance.index[0]
    best_acc = model_performance.loc[best_model, 'Accuracy']
    best_ci_lower = model_performance.loc[best_model, 'CI_Lower']
    best_ci_upper = model_performance.loc[best_model, 'CI_Upper']
    print(f"\nBest performing model: {best_model} ({best_acc:.2f}%, 95% CI: {best_ci_lower:.2f}% - {best_ci_upper:.2f}%)")
    
    # Find best scenario for each model with confidence intervals
    for model in ['LLAVA', 'QWEN2_VL']:
        model_data = df[df['Model'] == model]
        best_scenario_data = model_data.groupby('Scenario').agg({
            'Accuracy': 'mean',
            'CI_Lower': 'mean',
            'CI_Upper': 'mean'
        }).sort_values('Accuracy', ascending=False).iloc[0]
        
        best_scenario = model_data.groupby('Scenario')['Accuracy'].mean().idxmax()
        best_acc = best_scenario_data['Accuracy']
        best_ci_lower = best_scenario_data['CI_Lower']
        best_ci_upper = best_scenario_data['CI_Upper']
        print(f"{model} best scenario: {best_scenario} ({best_acc:.2f}%, 95% CI: {best_ci_lower:.2f}% - {best_ci_upper:.2f}%)")

if __name__ == "__main__":
    main() 