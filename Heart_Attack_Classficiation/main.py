import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model():
    try:
        # 1. Load Data
        logging.info("Loading dataset...")
        df = pd.read_csv('heart.csv')
        df.columns = df.columns.str.strip()

        # 2. Detect Target Column
        possible_targets = ['class', 'output', 'target']
        target_col = next((col for col in possible_targets if col in df.columns), df.columns[-1])
        logging.info(f"Target column identified as: '{target_col}'")

        X = df.drop(target_col, axis=1)
        y = df[target_col]

        # 3. Extract Advanced Statistics (Crucial for the Dashboard)
        logging.info("Calculating clinical baselines...")
        stats = {
            'healthy_mean': X[y == 0].mean(), # Average of healthy patients
            'sick_mean': X[y == 1].mean(),    # Average of high-risk patients
            'max_values': X.max(),            # For scaling radar charts
            'q75': X.quantile(0.75),          # The 75th percentile (Upper Normal Limit)
            'median': X.median()
        }

        # 4. Preprocessing
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 5. Split Data
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        # 6. Train Model (Optimized Random Forest)
        logging.info("Training Random Forest Ensemble...")
        model = RandomForestClassifier(
            n_estimators=300, 
            max_depth=15, 
            class_weight='balanced', 
            random_state=42
        )
        model.fit(X_train, y_train)

        # 7. Evaluate
        acc = accuracy_score(y_test, model.predict(X_test))
        logging.info(f"🎉 Model Trained Successfully! Accuracy: {acc * 100:.2f}%")

        # 8. Feature Importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values(by='importance', ascending=False)

        # 9. Save Artifacts
        pickle.dump(model, open('heart_model.pkl', 'wb'))
        pickle.dump(scaler, open('scaler.pkl', 'wb'))
        pickle.dump(X.columns.tolist(), open('feature_names.pkl', 'wb'))
        pickle.dump(stats, open('heart_stats.pkl', 'wb'))
        pickle.dump(feature_importance, open('feature_importance.pkl', 'wb'))
        
        logging.info("💾 System Ready. You may now run 'app.py'.")

    except FileNotFoundError:
        logging.error("❌ Error: 'heart.csv' not found. Please ensure the dataset is in the folder.")
    except Exception as e:
        logging.error(f"❌ Unexpected Error: {e}")

if __name__ == "__main__":
    train_model()