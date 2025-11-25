import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_tweedie_deviance, auc

def evaluate_predictions(y_true, y_pred, exposure, model_name="Model"):
    """
    Computes performance metrics for insurance claims modeling.
    
    Parameters:
    - y_true: Array-like, actual PurePremium values.
    - y_pred: Array-like, predicted PurePremium values.
    - exposure: Array-like, exposure weights (duration).
    - model_name: String, name for the column in the output DataFrame.
    
    Returns:
    - pd.DataFrame containing Bias, Deviance, MAE, RMSE, and Gini.
    """
    
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    exposure = np.asarray(exposure)

    # Bias (Weighted Average Difference)
    avg_true = np.average(y_true, weights=exposure)
    avg_pred = np.average(y_pred, weights=exposure)
    bias = avg_pred - avg_true

    # Deviance (Tweedie, p=1.5)
    deviance = mean_tweedie_deviance(y_true, y_pred, sample_weight=exposure, power=1.5)

    # MAE and RMSE (Weighted)
    mae = mean_absolute_error(y_true, y_pred, sample_weight=exposure)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=exposure))

    # 4. Gini Coefficient 
    ranking = np.argsort(y_pred)
    ranked_exposure = exposure[ranking]
    ranked_pure_premium = y_true[ranking]
    
    # Calculate cumulative shares
    cum_exposure = np.cumsum(ranked_exposure)
    cum_exposure /= cum_exposure[-1] # x-axis (fraction of population)
    
    cum_claims = np.cumsum(ranked_pure_premium * ranked_exposure)
    cum_claims /= cum_claims[-1]     # y-axis (fraction of losses)
    
    # Gini = 1 - 2 * Area Under Curve
    gini = 1 - 2 * auc(cum_exposure, cum_claims)

    # 5. Return DataFrame
    metrics = pd.Series({
        "Bias": bias,
        "Deviance (Tweedie)": deviance,
        "MAE": mae,
        "RMSE": rmse,
        "Gini": gini
    }, name=model_name)

    return metrics.to_frame()