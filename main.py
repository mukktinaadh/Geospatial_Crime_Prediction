import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("GEOSPATIAL CRIME PREDICTION")
print("Spatiotemporal Hotspot Forecasting")
print("="*70 + "\n")

class CrimePrediction:
    def __init__(self):
        self.crime_data = None

    def generate_crime_data(self, n_incidents=500):
        """Generate synthetic crime incidents"""
        print("🌍 Generating Crime Dataset...")

        # Simulate city area (lat/lon coordinates)
        # 3 hotspot areas with different patterns
        hotspot1 = np.random.multivariate_normal([40.7128, -74.0060], [[0.001, 0], [0, 0.001]], 200)
        hotspot2 = np.random.multivariate_normal([40.7580, -73.9855], [[0.0005, 0], [0, 0.0005]], 150)
        hotspot3 = np.random.multivariate_normal([40.7489, -73.9680], [[0.0008, 0], [0, 0.0008]], 150)

        locations = np.vstack([hotspot1, hotspot2, hotspot3])

        # Add random noise
        noise = np.random.uniform(low=[40.70, -74.02], high=[40.80, -73.95], size=(n_incidents - len(locations), 2))
        locations = np.vstack([locations, noise])

        # Time of day (hour)
        hours = np.concatenate([
            np.random.normal(22, 2, 300),  # Night crimes
            np.random.normal(14, 3, 200)   # Day crimes
        ])
        hours = np.clip(hours, 0, 23)

        # Crime types
        types = np.random.choice(['Theft', 'Assault', 'Burglary', 'Robbery'], n_incidents)

        self.crime_data = pd.DataFrame({
            'latitude': locations[:, 0],
            'longitude': locations[:, 1],
            'hour': hours[:n_incidents],
            'type': types
        })

        print(f"   Incidents: {len(self.crime_data)}")
        print(f"   Time Range: 0-23 hours")
        print(f"   Crime Types: {self.crime_data['type'].nunique()}\n")

    def detect_hotspots(self):
        """Detect crime hotspots using DBSCAN"""
        print("🎯 Detecting Crime Hotspots...")

        coords = self.crime_data[['latitude', 'longitude']].values

        # DBSCAN clustering
        clustering = DBSCAN(eps=0.01, min_samples=10)
        self.crime_data['cluster'] = clustering.fit_predict(coords)

        n_clusters = len(set(self.crime_data['cluster'])) - (1 if -1 in self.crime_data['cluster'] else 0)
        print(f"   Hotspots Detected: {n_clusters}")
        print(f"   Noise Points: {sum(self.crime_data['cluster'] == -1)}\n")

    def temporal_analysis(self):
        """Analyze temporal patterns"""
        print("⏰ Analyzing Temporal Patterns...")

        hourly_counts = self.crime_data.groupby('hour').size()
        peak_hour = hourly_counts.idxmax()

        print(f"   Peak Hour: {int(peak_hour)}:00")
        print(f"   Peak Incidents: {hourly_counts.max()}\n")

        return hourly_counts

    def visualize(self, hourly_counts):
        """Visualize crime patterns"""
        print("📊 Creating Visualizations...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Spatial hotspot map
        ax = axes[0, 0]
        scatter = ax.scatter(
            self.crime_data['longitude'],
            self.crime_data['latitude'],
            c=self.crime_data['cluster'],
            cmap='viridis',
            alpha=0.6,
            s=50
        )
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.set_title('Crime Hotspots (DBSCAN Clusters)', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, ax=ax, label='Cluster')
        ax.grid(alpha=0.3)

        # 2. Temporal pattern
        axes[0, 1].bar(hourly_counts.index, hourly_counts.values, color='steelblue', alpha=0.7)
        axes[0, 1].set_xlabel('Hour of Day', fontsize=12)
        axes[0, 1].set_ylabel('Number of Incidents', fontsize=12)
        axes[0, 1].set_title('Temporal Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].grid(alpha=0.3)

        # 3. Crime type distribution
        type_counts = self.crime_data['type'].value_counts()
        axes[1, 0].bar(type_counts.index, type_counts.values, color='coral', alpha=0.7)
        axes[1, 0].set_xlabel('Crime Type', fontsize=12)
        axes[1, 0].set_ylabel('Count', fontsize=12)
        axes[1, 0].set_title('Crime Type Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(alpha=0.3)

        # 4. Hotspot statistics
        hotspot_stats = self.crime_data[self.crime_data['cluster'] != -1].groupby('cluster').size()
        axes[1, 1].barh(hotspot_stats.index.astype(str), hotspot_stats.values, color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('Number of Incidents', fontsize=12)
        axes[1, 1].set_ylabel('Hotspot ID', fontsize=12)
        axes[1, 1].set_title('Incidents per Hotspot', fontsize=14, fontweight='bold')
        axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('crime_prediction_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Visualization saved: crime_prediction_analysis.png\n")
        plt.show()

def main():
    predictor = CrimePrediction()
    predictor.generate_crime_data(n_incidents=500)
    predictor.detect_hotspots()
    hourly_counts = predictor.temporal_analysis()
    predictor.visualize(hourly_counts)

    print("="*70)
    print("Crime Prediction Analysis Complete!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
