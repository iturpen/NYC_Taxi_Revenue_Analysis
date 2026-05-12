"""
NYC Taxi Data Analysis - December Revenue Optimization
======================================================
This script analyzes NYC taxi trip data to identify optimal pickup locations
and times for maximizing driver revenue.

Analysis Pipeline:
1. Data Cleaning & Feature Engineering
2. Exploratory Data Analysis with Visualizations
3. K-Means Clustering with Validation
4. Cluster Characterization
5. Business Recommendations

Author: Isabella Turpen
Date: May 2026
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


# ============================================================================
# PART 1: DATA LOADING AND CLEANING
# ============================================================================

def load_and_clean_data(filepath):
    """
    Load taxi data and apply initial filters.

    Filters applied:
    - Payment type 1 only (credit card payments for accurate tip data)
    - Exclude zones 1 and 265 (airports/special zones with different dynamics)

    Parameters:
    -----------
    filepath : str
        Path to the CSV file containing taxi trip data

    Returns:
    --------
    pd.DataFrame
        Cleaned taxi trip data
    """
    df = pd.read_csv(filepath)
    print(f"Initial dataset size: {len(df):,} trips")

    # Filter for credit card payments only (payment_type == 1)
    df = df[df["payment_type"] == 1]
    print(f"After payment filter: {len(df):,} trips (credit card only)")

    # Remove airport and special zones
    df = df[(df["PULocationID"] != 265) & (df["PULocationID"] != 1)]
    df = df[(df["DOLocationID"] != 265) & (df["DOLocationID"] != 1)]
    print(f"After zone filter: {len(df):,} trips (excluded zones 1, 265)\n")

    return df


# ============================================================================
# PART 2: FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Create derived features for analysis.

    Features created:
    - duration_minutes: Trip duration in minutes
    - revenue: Total revenue per trip (fare + extras + tax + tips)
    - pickup_hour: Hour of day for pickup

    Parameters:
    -----------
    df : pd.DataFrame
        Raw taxi trip data

    Returns:
    --------
    pd.DataFrame
        Data with engineered features
    """
    # Convert datetime columns
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])

    # Calculate trip duration in minutes
    df['duration_minutes'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60

    # Calculate total revenue per trip
    df['revenue'] = (
            df['fare_amount'] + df['extra'] +
            df['mta_tax'] + df['tip_amount']
    )

    # Extract hour from pickup datetime
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour

    return df


def aggregate_data(df):
    """
    Aggregate trip data by hour and pickup location.

    Aggregations include:
    - Total and average revenue metrics
    - Trip counts and durations
    - Distance and tip statistics

    Parameters:
    -----------
    df : pd.DataFrame
        Trip-level data with engineered features

    Returns:
    --------
    pd.DataFrame
        Aggregated data at hour-location level
    """
    df_agg = df.groupby(['pickup_hour', 'PULocationID']).agg(
        total_revenue=('revenue', 'sum'),
        total_duration=('duration_minutes', 'sum'),
        avg_duration=('duration_minutes', 'mean'),
        total_tips=('tip_amount', 'sum'),
        fare_amount=('fare_amount', 'sum'),
        avg_trip_distance=('trip_distance', 'mean'),
        count=("VendorID", "count")
    ).reset_index()

    # Filter for statistical significance (minimum 15 trips)
    df_agg = df_agg[df_agg['count'] >= 15]

    # Calculate derived metrics
    df_agg['revenue_per_minute'] = df_agg['total_revenue'] / df_agg['total_duration']
    df_agg['avg_tip_pct'] = (df_agg['total_tips'] / df_agg['fare_amount']) * 100

    # Filter outliers
    df_agg = df_agg[
        (df_agg["total_revenue"] > 0) &
        (df_agg['revenue_per_minute'] < 11) &
        (df_agg['avg_trip_distance'] < 200)
        ]

    print(f"Aggregated to {len(df_agg):,} hour-location combinations\n")

    return df_agg


# ============================================================================
# PART 3: EXPLORATORY DATA ANALYSIS
# ============================================================================


def visualize_temporal_patterns(df_agg):
    """
    Analyze and visualize temporal patterns in taxi operations.

    Parameters:
    -----------
    df_agg : pd.DataFrame
        Aggregated taxi data
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Temporal Pattern Analysis', fontsize=16, fontweight='bold')

    # 1. Revenue per minute by hour
    hourly_rpm = df_agg.groupby('pickup_hour')['revenue_per_minute'].mean()
    axes[0, 0].plot(hourly_rpm.index, hourly_rpm.values, marker='o', linewidth=2, markersize=8)
    axes[0, 0].fill_between(hourly_rpm.index, hourly_rpm.values, alpha=0.3)
    axes[0, 0].set_xlabel('Hour of Day')
    axes[0, 0].set_ylabel('Average Revenue per Minute ($)')
    axes[0, 0].set_title('Revenue Efficiency Throughout the Day')
    axes[0, 0].set_xticks(range(0, 24, 2))
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Tip percentage by hour
    hourly_tips = df_agg.groupby('pickup_hour')['avg_tip_pct'].mean()
    axes[0, 1].plot(hourly_tips.index, hourly_tips.values, marker='s',
                    linewidth=2, markersize=8, color='green')
    axes[0, 1].fill_between(hourly_tips.index, hourly_tips.values, alpha=0.3, color='green')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Average Tip Percentage (%)')
    axes[0, 1].set_title('Tipping Patterns Throughout the Day')
    axes[0, 1].set_xticks(range(0, 24, 2))
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Average trip distance by hour
    hourly_distance = df_agg.groupby('pickup_hour')['avg_trip_distance'].mean()
    axes[1, 0].bar(hourly_distance.index, hourly_distance.values,
                   edgecolor='black', alpha=0.7, color='coral')
    axes[1, 0].set_xlabel('Hour of Day')
    axes[1, 0].set_ylabel('Average Trip Distance (miles)')
    axes[1, 0].set_title('Trip Distance Patterns by Hour')
    axes[1, 0].set_xticks(range(0, 24, 2))

    # 4. Heatmap: Hour vs Key Metrics
    hourly_metrics = df_agg.groupby('pickup_hour').agg({
        'revenue_per_minute': 'mean',
        'avg_tip_pct': 'mean',
        'avg_trip_distance': 'mean',
        'count': 'sum'
    })

    # Normalize for heatmap
    hourly_metrics_norm = (hourly_metrics - hourly_metrics.min()) / (hourly_metrics.max() - hourly_metrics.min())

    sns.heatmap(hourly_metrics_norm.T, annot=False, cmap='YlOrRd',
                cbar_kws={'label': 'Normalized Value'}, ax=axes[1, 1])
    axes[1, 1].set_xlabel('Hour of Day')
    axes[1, 1].set_ylabel('Metric')
    axes[1, 1].set_title('Normalized Metrics Heatmap by Hour')
    axes[1, 1].set_yticklabels(['Revenue/Min', 'Tip %', 'Distance', 'Volume'], rotation=0)

    plt.tight_layout()
    plt.savefig('02_temporal_patterns.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("✓ Temporal pattern visualizations saved as '02_temporal_patterns.png'\n")


# ============================================================================
# PART 4: CLUSTERING ANALYSIS
# ============================================================================

def find_optimal_clusters(df_agg, k_range=range(3, 8)):
    """
    Determine optimal number of clusters using silhouette analysis.

    Parameters:
    -----------
    df_agg : pd.DataFrame
        Aggregated taxi data
    k_range : range
        Range of k values to test

    Returns:
    --------
    tuple
        (scaled_features, best_k, scaler, silhouette_scores)
    """
    features = ['total_revenue', 'total_duration', 'avg_duration', 'total_tips',
                'fare_amount', 'avg_trip_distance', 'count', 'revenue_per_minute',
                'avg_tip_pct']

    X = df_agg[features]

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Test different k values
    silhouette_scores = []
    inertias = []

    print("Evaluating clustering performance:")
    print("-" * 40)

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

        score = metrics.silhouette_score(X_scaled, labels)
        inertia = model.inertia_

        silhouette_scores.append(score)
        inertias.append(inertia)

        print(f"k={k}: Silhouette Score = {score:.3f}, Inertia = {inertia:.2f}")

    best_k = k_range[np.argmax(silhouette_scores)]
    print(f"\n✓ Optimal number of clusters: {best_k}")
    print(f"  Best silhouette score: {max(silhouette_scores):.3f}\n")

    # Visualize clustering metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Clustering Performance Evaluation', fontsize=16, fontweight='bold')

    # Silhouette scores
    axes[0].plot(list(k_range), silhouette_scores, marker='o', linewidth=2, markersize=10)
    axes[0].axvline(best_k, color='red', linestyle='--', label=f'Optimal k={best_k}')
    axes[0].set_xlabel('Number of Clusters (k)')
    axes[0].set_ylabel('Silhouette Score')
    axes[0].set_title('Silhouette Analysis')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(list(k_range))

    # Elbow curve
    axes[1].plot(list(k_range), inertias, marker='s', linewidth=2, markersize=10, color='orange')
    axes[1].axvline(best_k, color='red', linestyle='--', label=f'Optimal k={best_k}')
    axes[1].set_xlabel('Number of Clusters (k)')
    axes[1].set_ylabel('Inertia (Within-Cluster Sum of Squares)')
    axes[1].set_title('Elbow Method')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(list(k_range))

    plt.tight_layout()
    plt.savefig('03_clustering_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("✓ Clustering evaluation saved as '03_clustering_evaluation.png'\n")

    return X_scaled, best_k, scaler, silhouette_scores


# ============================================================================
# PART 5: CLUSTER ANALYSIS AND CHARACTERIZATION
# ============================================================================

def analyze_clusters(df_agg, X_scaled, best_k):
    """
    Fit final clustering model and characterize clusters.

    Parameters:
    -----------
    df_agg : pd.DataFrame
        Aggregated taxi data
    X_scaled : np.ndarray
        Scaled feature matrix
    best_k : int
        Optimal number of clusters

    Returns:
    --------
    tuple
        (df_with_clusters, cluster_summary)
    """
    # Fit final model
    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_agg["cluster"] = model.fit_predict(X_scaled)

    # Merge with zone names
    zones = pd.read_csv("taxi_zone_lookup.csv")
    df_final = df_agg.merge(zones, left_on='PULocationID', right_on='LocationID', how='left')
    df_final = df_final.drop(['LocationID', 'Borough', 'service_zone'], axis=1)

    # Calculate cluster statistics
    cluster_summary = df_final.groupby('cluster').agg({
        'revenue_per_minute': 'mean',
        'avg_trip_distance': 'mean',
        'avg_duration': 'mean',
        'avg_tip_pct': 'mean',
        'count': ['mean', 'sum'],
        'pickup_hour': 'mean'
    }).round(2)

    cluster_summary.columns = ['Avg_RPM', 'Avg_Distance', 'Avg_Duration',
                               'Avg_Tip_Pct', 'Avg_Trips', 'Total_Trips', 'Avg_Hour']

    print("=" * 80)
    print("CLUSTER SUMMARY STATISTICS")
    print("=" * 80)
    print(cluster_summary.to_string())
    print("\n")

    return df_final, cluster_summary


def visualize_clusters(df_final, cluster_summary):
    """
    Create comprehensive cluster visualizations.

    Parameters:
    -----------
    df_final : pd.DataFrame
        Data with cluster assignments
    cluster_summary : pd.DataFrame
        Aggregated cluster statistics
    """
    n_clusters = len(cluster_summary)

    # Figure 1: Cluster Characteristics
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Cluster Characteristics Comparison', fontsize=16, fontweight='bold')

    # 1. Revenue per minute by cluster
    axes[0, 0].bar(cluster_summary.index, cluster_summary['Avg_RPM'],
                   edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Cluster')
    axes[0, 0].set_ylabel('Average Revenue per Minute ($)')
    axes[0, 0].set_title('Revenue Efficiency by Cluster')
    axes[0, 0].axhline(cluster_summary['Avg_RPM'].mean(), color='red',
                       linestyle='--', label='Overall Mean')
    axes[0, 0].legend()

    # 2. Trip volume by cluster
    axes[0, 1].bar(cluster_summary.index, cluster_summary['Total_Trips'],
                   edgecolor='black', alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Cluster')
    axes[0, 1].set_ylabel('Total Trips')
    axes[0, 1].set_title('Trip Volume by Cluster')

    # 3. Tip percentage by cluster
    axes[1, 0].bar(cluster_summary.index, cluster_summary['Avg_Tip_Pct'],
                   edgecolor='black', alpha=0.7, color='coral')
    axes[1, 0].set_xlabel('Cluster')
    axes[1, 0].set_ylabel('Average Tip Percentage (%)')
    axes[1, 0].set_title('Tipping Behavior by Cluster')
    axes[1, 0].axhline(cluster_summary['Avg_Tip_Pct'].mean(), color='red',
                       linestyle='--', label='Overall Mean')
    axes[1, 0].legend()

    # 4. Multi-metric comparison
    metrics_to_plot = cluster_summary[['Avg_RPM', 'Avg_Distance', 'Avg_Duration', 'Avg_Tip_Pct']]
    metrics_norm = (metrics_to_plot - metrics_to_plot.min()) / (metrics_to_plot.max() - metrics_to_plot.min())

    x = np.arange(len(cluster_summary))
    width = 0.2

    axes[1, 1].bar(x - 1.5 * width, metrics_norm['Avg_RPM'], width, label='Revenue/Min', alpha=0.8)
    axes[1, 1].bar(x - 0.5 * width, metrics_norm['Avg_Distance'], width, label='Distance', alpha=0.8)
    axes[1, 1].bar(x + 0.5 * width, metrics_norm['Avg_Duration'], width, label='Duration', alpha=0.8)
    axes[1, 1].bar(x + 1.5 * width, metrics_norm['Avg_Tip_Pct'], width, label='Tip %', alpha=0.8)

    axes[1, 1].set_xlabel('Cluster')
    axes[1, 1].set_ylabel('Normalized Value')
    axes[1, 1].set_title('Normalized Multi-Metric Comparison')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(cluster_summary.index)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('04_cluster_characteristics.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("✓ Cluster characteristics saved as '04_cluster_characteristics.png'\n")


# ============================================================================
# PART 6: BUSINESS INSIGHTS AND RECOMMENDATIONS
# ============================================================================

def generate_insights(df_final, cluster_summary):
    """
    Generate actionable business insights from cluster analysis.

    Parameters:
    -----------
    df_final : pd.DataFrame
        Data with cluster assignments and zone names
    cluster_summary : pd.DataFrame
        Aggregated cluster statistics
    """
    print("=" * 80)
    print("DETAILED CLUSTER INSIGHTS")
    print("=" * 80)

    for cluster_id in sorted(df_final['cluster'].unique()):
        cluster_data = cluster_summary.loc[cluster_id]

        print(f"\n{'=' * 80}")
        print(f"CLUSTER {cluster_id}")
        print(f"{'=' * 80}")
        print(f"   • Revenue per Minute: ${cluster_data['Avg_RPM']:.2f}")
        print(f"   • Average Trip Distance: {cluster_data['Avg_Distance']:.1f} miles")
        print(f"   • Average Duration: {cluster_data['Avg_Duration']:.1f} minutes")
        print(f"   • Average Tip %: {cluster_data['Avg_Tip_Pct']:.1f}%")
        print(f"   • Total Trips: {int(cluster_data['Total_Trips']):,}")
        print(f"   • Peak Hour: ~{int(cluster_data['Avg_Hour'])}:00")

        # Characterization
        characteristics = []
        if cluster_data['Avg_RPM'] > cluster_summary['Avg_RPM'].mean():
            characteristics.append("HIGH REVENUE")
        if cluster_data['Avg_Tip_Pct'] > cluster_summary['Avg_Tip_Pct'].mean():
            characteristics.append("HIGH TIP")
        if cluster_data['Total_Trips'] > cluster_summary['Total_Trips'].mean():
            characteristics.append("HIGH VOLUME")

        if characteristics:
            print(f"\n   CHARACTERISTICS: {' | '.join(characteristics)}")

    # Find best cluster
    best_cluster = cluster_summary['Avg_RPM'].idxmax()
    best_rpm = cluster_summary.loc[best_cluster, 'Avg_RPM']
    best_hour = int(cluster_summary.loc[best_cluster, 'Avg_Hour'])

    print(f"\n\n{'=' * 80}")
    print("KEY RECOMMENDATIONS")
    print(f"{'=' * 80}")
    print(f"\n1. TARGET CLUSTER: Cluster {best_cluster}")
    print(f"   • Highest revenue per minute: ${best_rpm:.2f}/min")
    print(f"   • Optimal pickup time: Around {best_hour}:00")

    # Top zones in best cluster
    top_zones = df_final[df_final['cluster'] == best_cluster].groupby('Zone').agg({
        'revenue_per_minute': 'mean',
        'count': 'sum'
    }).sort_values('revenue_per_minute', ascending=False).head(5)

    print(f"\n2. TOP 5 ZONES IN BEST CLUSTER:")
    for idx, (zone, row) in enumerate(top_zones.iterrows(), 1):
        print(f"   {idx}. {zone}: ${row['revenue_per_minute']:.2f}/min ({int(row['count'])} trips)")

    # Time-based insights
    hourly_rpm = df_final.groupby('pickup_hour')['revenue_per_minute'].mean().sort_values(ascending=False)
    print(f"\n3. BEST HOURS OVERALL:")
    for hour in hourly_rpm.head(3).index:
        print(f"   • {int(hour)}:00 - ${hourly_rpm[hour]:.2f}/min average")

    print(f"\n{'=' * 80}\n")

    # Create recommendation visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Business Recommendations Dashboard', fontsize=16, fontweight='bold')

    # 1. Top zones in best cluster
    axes[0, 0].barh(range(len(top_zones)), top_zones['revenue_per_minute'].values,
                    edgecolor='black', alpha=0.7, color='gold')
    axes[0, 0].set_yticks(range(len(top_zones)))
    axes[0, 0].set_yticklabels(top_zones.index, fontsize=9)
    axes[0, 0].set_xlabel('Revenue per Minute ($)')
    axes[0, 0].set_title(f'Top 5 Zones in Best Cluster (Cluster {best_cluster})')
    axes[0, 0].invert_yaxis()

    # 2. Best hours overall
    top_hours = hourly_rpm.head(10)
    axes[0, 1].bar(top_hours.index, top_hours.values, edgecolor='black', alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Average Revenue per Minute ($)')
    axes[0, 1].set_title('Top 10 Most Profitable Hours')
    axes[0, 1].set_xticks(top_hours.index)

    # 3. Cluster comparison heatmap
    cluster_metrics = cluster_summary[['Avg_RPM', 'Avg_Tip_Pct', 'Avg_Distance', 'Total_Trips']]
    cluster_metrics_norm = (cluster_metrics - cluster_metrics.min()) / (cluster_metrics.max() - cluster_metrics.min())

    sns.heatmap(cluster_metrics_norm.T, annot=True, fmt='.2f', cmap='RdYlGn',
                cbar_kws={'label': 'Normalized Value'}, ax=axes[1, 0])
    axes[1, 0].set_xlabel('Cluster')
    axes[1, 0].set_ylabel('Metric')
    axes[1, 0].set_title('Cluster Performance Heatmap')
    axes[1, 0].set_yticklabels(['Revenue/Min', 'Tip %', 'Distance', 'Volume'], rotation=0)

    # 4. Hour-Cluster heatmap for revenue
    hour_cluster_rpm = df_final.pivot_table(
        values='revenue_per_minute',
        index='pickup_hour',
        columns='cluster',
        aggfunc='mean'
    )

    sns.heatmap(hour_cluster_rpm, annot=True, fmt='.2f', cmap='YlOrRd',
                cbar_kws={'label': 'Revenue per Minute ($)'}, ax=axes[1, 1])
    axes[1, 1].set_xlabel('Cluster')
    axes[1, 1].set_ylabel('Hour of Day')
    axes[1, 1].set_title('Revenue per Minute: Hour × Cluster')

    plt.tight_layout()
    plt.savefig('06_business_recommendations.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("✓ Business recommendations saved as '06_business_recommendations.png'\n")

    return df_final


# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """
    Execute the complete NYC taxi revenue optimization analysis pipeline.
    """
    print("\n" + "=" * 80)
    print("NYC TAXI REVENUE OPTIMIZATION ANALYSIS")
    print("=" * 80 + "\n")

    # Step 1: Load and clean data
    print("STEP 1: Loading and cleaning data...")
    print("-" * 80)
    df = load_and_clean_data("taxi_december.csv")

    # Step 2: Engineer features
    print("STEP 2: Engineering features...")
    print("-" * 80)
    df = engineer_features(df)

    # Step 3: Aggregate data
    print("STEP 3: Aggregating data...")
    print("-" * 80)
    df_agg = aggregate_data(df)

    # Step 4: Exploratory data analysis
    print("STEP 4: Exploratory data analysis...")
    print("-" * 80)

    visualize_temporal_patterns(df_agg)

    # Step 5: Find optimal clusters
    print("STEP 5: Clustering analysis...")
    print("-" * 80)
    X_scaled, best_k, scaler, silhouette_scores = find_optimal_clusters(df_agg)

    # Step 6: Analyze and characterize clusters
    print("STEP 6: Cluster characterization...")
    print("-" * 80)
    df_final, cluster_summary = analyze_clusters(df_agg, X_scaled, best_k)

    # Step 7: Visualize clusters
    print("STEP 7: Creating cluster visualizations...")
    print("-" * 80)
    visualize_clusters(df_final, cluster_summary)

    # Step 8: Generate business insights
    print("STEP 8: Generating business insights...")
    print("-" * 80)
    df_final = generate_insights(df_final, cluster_summary)

    # Step 9: Save results
    print("STEP 9: Saving results...")
    print("-" * 80)
    df_final.to_csv('taxi_analysis_results.csv', index=False)
    cluster_summary.to_csv('cluster_summary.csv')
    print("✓ Results saved to 'taxi_analysis_results.csv'")
    print("✓ Cluster summary saved to 'cluster_summary.csv'\n")

    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")

    print("  • 02_temporal_patterns.png")
    print("  • 03_clustering_evaluation.png")
    print("  • 04_cluster_characteristics.png")
    print("  • 05_cluster_distribution.png")
    print("  • 06_business_recommendations.png")
    print("  • taxi_analysis_results.csv")
    print("  • cluster_summary.csv")
    print("\n")


if __name__ == "__main__":
    main()