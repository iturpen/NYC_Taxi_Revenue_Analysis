# NYC Taxi Revenue Optimization Analysis

A data-driven approach to identifying optimal pickup locations and times for maximizing NYC taxi driver revenue using machine learning clustering techniques.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Data Requirements](#data-requirements)
- [Analysis Pipeline](#analysis-pipeline)
- [Output Files](#output-files)
- [Methodology](#methodology)
- [Dependencies](#dependencies)
- [Author](#author)

---

## Overview

This project analyzes NYC taxi trip data from December to help drivers optimize their revenue by identifying high-revenue pickup locations, optimal pickup times, behavioral patterns in tipping, and strategic clusters of hour-location combinations.

Using K-Means clustering with silhouette analysis, the system segments pickup opportunities into distinct groups and provides actionable recommendations for revenue maximization.

---

## Features

- Automated data cleaning and filtering
- Feature engineering for revenue metrics and temporal patterns
- Exploratory data analysis with visualizations
- Optimal cluster detection using silhouette analysis
- Detailed cluster characterization
- Business recommendations with top zones and hours
- Professional visualizations and reports

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

Clone the repository:

git clone https://github.com/yourusername/nyc-taxi-revenue-optimization.git
cd nyc-taxi-revenue-optimization

pip install pandas numpy scikit-learn matplotlib seaborn

## Usage

Ensure you have the required data files:

- `taxi_december.csv` - NYC taxi trip data
- `taxi_zone_lookup.csv` - Zone name mappings

Run the analysis:

python taxi_revenue_analysis.py

## Data Requirements

### taxi_december.csv

Required columns:

- `tpep_pickup_datetime` - Pickup timestamp
- `tpep_dropoff_datetime` - Dropoff timestamp
- `PULocationID` - Pickup location zone ID
- `DOLocationID` - Dropoff location zone ID
- `payment_type` - Payment method (1 = credit card)
- `fare_amount` - Base fare
- `extra` - Extra charges
- `mta_tax` - MTA tax
- `tip_amount` - Tip amount
- `trip_distance` - Trip distance in miles
- `VendorID` - Vendor identifier

### taxi_zone_lookup.csv

Required columns:

- `LocationID` - Zone identifier
- `Zone` - Zone name
- `Borough` - NYC borough
- `service_zone` - Service zone classification

### Data Source

NYC Taxi & Limousine Commission (TLC) Trip Record Data:  
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## Analysis Pipeline

The analysis follows a 9-step pipeline:

1. **Data Loading & Cleaning** - Filters for credit card payments and excludes airport zones
2. **Feature Engineering** - Creates duration, revenue, and temporal features
3. **Data Aggregation** - Groups by hour and location with statistical filtering
4. **Exploratory Data Analysis** - Analyzes temporal patterns and trends
5. **Optimal Cluster Detection** - Tests k=3 to k=7 using silhouette scores
6. **Cluster Analysis** - Fits final model and calculates statistics
7. **Cluster Visualization** - Creates comparison charts and heatmaps
8. **Business Insights Generation** - Identifies top zones and optimal hours
9. **Results Export** - Saves CSV files and visualizations

## Output Files

### Visualizations

- `02_temporal_patterns.png` - Revenue, tips, and distance patterns by hour
- `03_clustering_evaluation.png` - Silhouette scores and elbow curve
- `04_cluster_characteristics.png` - Cluster comparison across key metrics
- `06_business_recommendations.png` - Top zones, hours, and strategic heatmaps

### Data Files

- `taxi_analysis_results.csv` - Complete dataset with cluster assignments
- `cluster_summary.csv` - Aggregated statistics for each cluster

## Methodology

### Clustering Approach

**Algorithm:** K-Means Clustering with StandardScaler normalization

**Features Used (9 dimensions):**

- Total revenue
- Total duration
- Average duration
- Total tips
- Fare amount
- Average trip distance
- Trip count
- Revenue per minute
- Average tip percentage

**Validation:** Silhouette analysis to optimize cluster count

### Data Filters

- **Payment Type:** Credit card only (payment_type == 1)
- **Zone Exclusions:** Zones 1 and 265 (airports)
- **Minimum Trips:** 15 trips per hour-location for statistical significance
- **Outlier Removal:** Revenue per minute < $11, trip distance < 200 miles

## Dependencies
- **pandas>=1.3.0**
- **numpy>=1.21.0**
- **scikit-learn>=0.24.0**
- **matplotlib>=3.4.0**
- **seaborn>=0.11.0**


## Author

**Isabella Turpen**  
Project Date: May 2026


## License

This project is licensed under the MIT License.


## Acknowledgments

- NYC Taxi & Limousine Commission for providing open data
- scikit-learn community for clustering implementations
