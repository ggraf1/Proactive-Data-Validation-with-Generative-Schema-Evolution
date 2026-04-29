import pandas as pd
from sklearn.ensemble import IsolationForest
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SchemaEvolutionModule:
    """
    Module that analyzes incoming data against an existing schema and
    generatively proposes updates to the schema if novel features or
    significant changes in data types are detected.
    """
    def __init__(self):
        pass

    def propose_schema_update(self, current_schema, new_data):
        """
        Analyzes new_data to propose updates to current_schema.

        Args:
            current_schema (dict): Mapping of feature names to their expected types.
                                   Example: {'age': 'int64', 'name': 'object'}
            new_data (pd.DataFrame): Incoming data batch.

        Returns:
            dict: Proposed updated schema.
            list: List of explanations/proposals for changes.
        """
        proposed_schema = current_schema.copy()
        proposals = []

        # Check for new features and data type changes
        for col in new_data.columns:
            inferred_type = str(new_data[col].dtype)

            if col not in proposed_schema:
                proposals.append(f"Proposed Addition: Feature '{col}' detected with type '{inferred_type}'.")
                proposed_schema[col] = inferred_type
            else:
                existing_type = proposed_schema[col]
                # Relaxed check for numerics (e.g., int64 changing to float64)
                if existing_type != inferred_type:
                    # Let's consider a basic heuristic: if it changes from int to float, it's an evolution
                    if ('int' in existing_type and 'float' in inferred_type) or \
                       ('float' in existing_type and 'int' in inferred_type):
                         proposals.append(f"Proposed Update: Feature '{col}' changed type from '{existing_type}' to '{inferred_type}'. Updating to more general numeric type 'float64'.")
                         proposed_schema[col] = 'float64'
                    elif existing_type != 'object' and inferred_type == 'object':
                        proposals.append(f"Proposed Update: Feature '{col}' changed type from '{existing_type}' to '{inferred_type}'. This might indicate mixed types or missing values. Evolving to 'object'.")
                        proposed_schema[col] = 'object'
                    else:
                        proposals.append(f"Proposed Update: Feature '{col}' type changed from '{existing_type}' to '{inferred_type}'. Updating schema.")
                        proposed_schema[col] = inferred_type

        # Check for removed features (optional for strict schemas, but good for generative evolution)
        for col in list(proposed_schema.keys()):
            if col not in new_data.columns:
                proposals.append(f"Proposed Removal: Feature '{col}' is missing in the new data.")
                # We could remove it, but often we just keep it as optional.
                # For this implementation, we will mark it as missing but not remove it from the proposed schema.
                pass

        if proposals:
            logger.info("Schema updates proposed based on new data distribution/features.")
            for p in proposals:
                logger.info(p)
        else:
            logger.info("No schema updates needed.")

        return proposed_schema, proposals

class ProactiveAnomalyDetector:
    """
    Enhances the validation module to not only detect data drift but also to
    identify novel data anomalies using unsupervised learning techniques
    (e.g., Isolation Forest).
    """
    def __init__(self, contamination=0.05, random_state=42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(contamination=self.contamination, random_state=self.random_state)
        self.is_fitted = False

    def fit(self, data):
        """
        Fits the anomaly detection model on historical/baseline numerical data.

        Args:
            data (pd.DataFrame): Baseline data. Only numerical columns are used.
        """
        numeric_data = data.select_dtypes(include=['number'])
        if numeric_data.empty:
            logger.warning("No numeric columns available to fit the Isolation Forest model.")
            return

        self.model.fit(numeric_data)
        self.is_fitted = True
        logger.info("ProactiveAnomalyDetector successfully fitted.")

    def detect_anomalies(self, data):
        """
        Detects anomalies in the incoming data.

        Args:
            data (pd.DataFrame): Incoming data.

        Returns:
            list: Alerts and explanations for anomalies.
        """
        alerts = []
        if not self.is_fitted:
            logger.error("Model is not fitted. Please call fit() before detect_anomalies().")
            return alerts

        numeric_data = data.select_dtypes(include=['number'])
        if numeric_data.empty:
            logger.warning("No numeric columns available in incoming data for anomaly detection.")
            return alerts

        # 1 means inlier, -1 means outlier
        predictions = self.model.predict(numeric_data)

        # Determine the indexes of the anomalies
        anomaly_indices = numeric_data.index[predictions == -1].tolist()

        if anomaly_indices:
            logger.warning(f"Detected {len(anomaly_indices)} anomalies in the data.")
            for idx in anomaly_indices:
                row = data.loc[idx]
                explanation = f"Row {idx} flagged as anomalous. Data point: {row.to_dict()}."
                alerts.append({
                    "index": idx,
                    "explanation": explanation
                })
        else:
            logger.info("No anomalies detected in the incoming data.")

        return alerts

if __name__ == "__main__":
    # Test Schema Evolution
    schema_module = SchemaEvolutionModule()
    current_schema = {'age': 'int64', 'salary': 'float64'}
    new_data = pd.DataFrame({'age': [25, 30], 'salary': [50000.0, 60000.0], 'department': ['HR', 'Engineering']})

    proposed_schema, proposals = schema_module.propose_schema_update(current_schema, new_data)
    print("Proposed Schema:", proposed_schema)
    print("Proposals:", proposals)

    print("\n--- Testing Anomaly Detection ---")
    detector = ProactiveAnomalyDetector()
    baseline_data = pd.DataFrame({'age': [25, 30, 22, 28, 35, 40, 26, 29, 31, 24],
                                  'salary': [50000, 60000, 48000, 58000, 70000, 80000, 52000, 59000, 62000, 49000]})
    detector.fit(baseline_data)

    # Introduce an anomaly (very high salary and age)
    incoming_data = pd.DataFrame({'age': [27, 85], 'salary': [55000, 500000]})
    alerts = detector.detect_anomalies(incoming_data)
    for alert in alerts:
        print(f"Alert: {alert['explanation']}")
