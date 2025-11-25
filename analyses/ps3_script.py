# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import dalex as dx

from dask_ml.preprocessing import Categorizer
from glum import GeneralizedLinearRegressor, TweedieDistribution
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import auc
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from ps3.data import create_sample_split, load_transform
from ps3.evaluation import evaluate_predictions

# %%
# load data
df = load_transform()
df.head()

# %%
# Train benchmark tweedie model. This is entirely based on the glum tutorial.
weight = df["Exposure"].values
df["PurePremium"] = df["ClaimAmountCut"] / df["Exposure"]
y = df["PurePremium"]
# TODO: Why do you think, we divide by exposure here to arrive at our outcome variable?
# It is so that the outcome is comparable accross different individuals with different exposures, hence the "PurePremium" column
# now acts more like a rate than an absolute value. 

# TODO: use your create_sample_split function here
df = create_sample_split(df, "IDpol")
train = np.where(df["sample"] == "train")
test = np.where(df["sample"] == "test")
df_train = df.iloc[train].copy()
df_test = df.iloc[test].copy()

categoricals = ["VehBrand", "VehGas", "Region", "Area", "DrivAge", "VehAge", "VehPower"]

predictors = categoricals + ["BonusMalus", "Density"]
glm_categorizer = Categorizer(columns=categoricals)

X_train_t = glm_categorizer.fit_transform(df[predictors].iloc[train])
X_test_t = glm_categorizer.transform(df[predictors].iloc[test])
y_train_t, y_test_t = y.iloc[train], y.iloc[test]
w_train_t, w_test_t = weight[train], weight[test]

TweedieDist = TweedieDistribution(1.5)
t_glm1 = GeneralizedLinearRegressor(family=TweedieDist, l1_ratio=1, fit_intercept=True)
t_glm1.fit(X_train_t, y_train_t, sample_weight=w_train_t)


pd.DataFrame(
    {"coefficient": np.concatenate(([t_glm1.intercept_], t_glm1.coef_))},
    index=["intercept"] + t_glm1.feature_names_,
).T

df_test["pp_t_glm1"] = t_glm1.predict(X_test_t)
df_train["pp_t_glm1"] = t_glm1.predict(X_train_t)

print(
    "training loss t_glm1:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_glm1"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm1:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_glm1"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * t_glm1.predict(X_test_t)),
    )
)
# %%
# TODO: Let's add splines for BonusMalus and Density and use a Pipeline.
# Steps: 
# 1. Define a Pipeline which chains a StandardScaler and SplineTransformer. 
#    Choose knots="quantile" for the SplineTransformer and make sure, we 
#    are only including one intercept in the final GLM. 
# 2. Put the transforms together into a ColumnTransformer. Here we use OneHotEncoder for the categoricals.
# 3. Chain the transforms together with the GLM in a Pipeline.

# Let's put together a pipeline
numeric_cols = ["BonusMalus", "Density"]
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('spline', SplineTransformer(knots="quantile"))
])
preprocessor = ColumnTransformer(
    transformers=[
        # TODO
        ("num", numeric_transformer, numeric_cols),
        ("cat", OneHotEncoder(sparse_output=False, drop="first"), categoricals),
    ]
)
preprocessor.set_output(transform="pandas")
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GeneralizedLinearRegressor(family=TweedieDistribution(1.5), l1_ratio=1, fit_intercept=True))
    ]
)

# let's have a look at the pipeline
model_pipeline

# let's check that the transforms worked
model_pipeline[:-1].fit_transform(df_train)

model_pipeline.fit(df_train, y_train_t, model__sample_weight=w_train_t)

pd.DataFrame(
    {
        "coefficient": np.concatenate(
            ([model_pipeline[-1].intercept_], model_pipeline[-1].coef_)
        )
    },
    index=["intercept"] + model_pipeline[-1].feature_names_,
).T

df_test["pp_t_glm2"] = model_pipeline.predict(df_test)
df_train["pp_t_glm2"] = model_pipeline.predict(df_train)

print(
    "training loss t_glm2:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_glm2"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm2:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_glm2"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_glm2"]),
    )
)

# %%
# TODO: Let's use a LGBM instead as an estimator.
# Steps
# 1: Define the modelling pipeline. Tip: This can simply be a LGBMRegressor based on X_train_t from before.
# 2. Make sure we are choosing the correct objective for our estimator.

model_pipeline_LGBM = LGBMRegressor(
    objective='tweedie',
    tweedie_variance_power=1.5, # Same as our GLM's Tweedie(1.5)
    n_estimators=200,           # Number of trees
    learning_rate=0.05,         # Slows down learning to reduce overfitting
    num_leaves=31,              # Default, controls complexity
    max_depth=7,                # Controls tree depth to reduce overfitting
    random_state=42,
    n_jobs=-1
)

model_pipeline_LGBM.fit(X_train_t, y_train_t, sample_weight=w_train_t)
df_test["pp_t_lgbm"] = model_pipeline_LGBM.predict(X_test_t)
df_train["pp_t_lgbm"] = model_pipeline_LGBM.predict(X_train_t)
print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

# %%
# TODO: Let's tune the LGBM to reduce overfitting.
# Steps:
# 1. Define a `GridSearchCV` object with our lgbm pipeline/estimator. Tip: Parameters for a specific step of the pipeline
# can be passed by <step_name>__param. 

# Note: Typically we tune many more parameters and larger grids,
# but to save compute time here, we focus on getting the learning rate
# and the number of estimators somewhat aligned -> tune learning_rate and n_estimators

lgbm_estimator = LGBMRegressor(
    objective='tweedie',
    tweedie_variance_power=1.5,
    random_state=42,
    n_jobs=-1
)

# Define the parameter grid to search
# We tune learning_rate and n_estimators as requested
param_grid = {
    'learning_rate': [0.05, 0.1],
    'n_estimators': [100, 200]
}

# Define the GridSearchCV object
# We use 3-fold cross-validation (cv=3) for speed.
# 'neg_mean_tweedie_deviance' is the correct scoring for this model.

cv = GridSearchCV(
    estimator=lgbm_estimator,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1
)

cv.fit(X_train_t, y_train_t, sample_weight=w_train_t)

df_test["pp_t_lgbm"] = cv.best_estimator_.predict(X_test_t)
df_train["pp_t_lgbm"] = cv.best_estimator_.predict(X_train_t)

print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_lgbm"]),
    )
)

# %%
# Let's compare the sorting of the pure premium predictions


# Source: https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html
def lorenz_curve(y_true, y_pred, exposure):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    exposure = np.asarray(exposure)

    # order samples by increasing predicted risk:
    ranking = np.argsort(y_pred)
    ranked_exposure = exposure[ranking]
    ranked_pure_premium = y_true[ranking]
    cumulated_claim_amount = np.cumsum(ranked_pure_premium * ranked_exposure)
    cumulated_claim_amount /= cumulated_claim_amount[-1]
    cumulated_samples = np.linspace(0, 1, len(cumulated_claim_amount))
    return cumulated_samples, cumulated_claim_amount


fig, ax = plt.subplots(figsize=(8, 8))

for label, y_pred in [
    ("LGBM", df_test["pp_t_lgbm"]),
    ("GLM Benchmark", df_test["pp_t_glm1"]),
    ("GLM Splines", df_test["pp_t_glm2"]),
]:
    ordered_samples, cum_claims = lorenz_curve(
        df_test["PurePremium"], y_pred, df_test["Exposure"]
    )
    gini = 1 - 2 * auc(ordered_samples, cum_claims)
    label += f" (Gini index: {gini: .3f})"
    ax.plot(ordered_samples, cum_claims, linestyle="-", label=label)

# Oracle model: y_pred == y_test
ordered_samples, cum_claims = lorenz_curve(
    df_test["PurePremium"], df_test["PurePremium"], df_test["Exposure"]
)
gini = 1 - 2 * auc(ordered_samples, cum_claims)
label = f"Oracle (Gini index: {gini: .3f})"
ax.plot(ordered_samples, cum_claims, linestyle="-.", color="gray", label=label)

# Random baseline
ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Random baseline")
ax.set(
    title="Lorenz Curves",
    xlabel="Fraction of policyholders\n(ordered by model from safest to riskiest)",
    ylabel="Fraction of total claim amount",
)
ax.legend(loc="upper left")
plt.plot()

# %%
################### After this comment is where Problem Set 4 Starts ########################

# %%
#PS4 Ex1
b_malus_stats = df.groupby('BonusMalus').apply(
    lambda x: x['ClaimNb'].sum() / x['Exposure'].sum()
).reset_index(name='Average Claim Rate')

# Plot
plt.figure(figsize=(10, 5))
plt.plot(b_malus_stats['BonusMalus'], b_malus_stats['Average Claim Rate'], marker='o')
plt.title("Empirical Average Claim Rate by BonusMalus")
plt.xlabel("Average Claim Rate")
plt.ylabel("Frequency")
plt.grid(True, alpha=0.3)
plt.show()

# We need the monotonicity constraint to ensure that more risk drivers do not need to pay a lower insurance premium. 

monotone_constraints = [1 if col == "BonusMalus" else 0 for col in predictors]

pipeline_constrained = Pipeline([
    ('categorizer', Categorizer(columns=categoricals)), 
    ('model', LGBMRegressor(
        objective='tweedie',
        tweedie_variance_power=1.5,
        monotone_constraints=monotone_constraints, # <--- Constraint applied here
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    'model__learning_rate': [0.05, 0.1, 0.2],
    'model__n_estimators': [100, 200]
}

cv_constrained = GridSearchCV(
    estimator=pipeline_constrained,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1
)

print("Training Constrained LGBM Pipeline with GridSearch...")
cv_constrained.fit(df_train[predictors], y_train_t, model__sample_weight=w_train_t)

# Predict using the "Best Estimator"
df_test["pp_t_lgbm_constrained"] = cv_constrained.best_estimator_.predict(df_test[predictors])
df_train["pp_t_lgbm_constrained"] = cv_constrained.best_estimator_.predict(df_train[predictors])


# --- Performance Check ---
print("Best Params found:", cv_constrained.best_params_)

print(
    "testing loss constrained_lgbm:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm_constrained"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

# %%
#PS4 Ex2

#Take the Parameters from the best CV estimator
best_pipeline = cv_constrained.best_estimator_
categorizer = best_pipeline.named_steps['categorizer']
best_lgbm_model = best_pipeline.named_steps['model']

# Transform the Data Manually
X_train_transformed = categorizer.transform(df_train[predictors])
X_test_transformed = categorizer.transform(df_test[predictors])

# Fit the Model 
best_lgbm_model.fit(
    X_train_transformed, y_train_t,
    sample_weight=w_train_t,
    eval_set=[(X_train_transformed, y_train_t), (X_test_transformed, y_test_t)],
    eval_names=['Train', 'Test'],
    eval_metric='tweedie',  # We want to watch the Tweedie deviance go down
    # verbose=False # Keep it False if you don't want 200 lines of print output
)

# Plot the Learning Curve 
print("Plotting learning curve...")
ax = lgb.plot_metric(best_lgbm_model, metric='tweedie', figsize=(10, 6))
plt.title("Learning Curve (Tweedie Deviance)")
plt.show()

# %%
#PS4 Ex3
# Evaluate Unconstrained LGBM
res_unconstrained = evaluate_predictions(
    y_true=df_test["PurePremium"],
    y_pred=df_test["pp_t_lgbm"],
    exposure=df_test["Exposure"],
    model_name="LGBM Unconstrained"
)

# Evaluate Constrained LGBM
res_constrained = evaluate_predictions(
    y_true=df_test["PurePremium"],
    y_pred=df_test["pp_t_lgbm_constrained"],
    exposure=df_test["Exposure"],
    model_name="LGBM Constrained"
)

# Concatenate and Print
comparison_df = pd.concat([res_unconstrained, res_constrained], axis=1)
print(comparison_df)

# %%
#PS4 Ex4

print("Creating Constrained Explainer...")
explainer_constrained = dx.Explainer(
    cv_constrained.best_estimator_,  # The constrained pipeline
    df_train[predictors],            # The data (X)
    y_train_t,                       # The true targets (y)
    label="Constrained LGBM",        # Label for the plot legend
    verbose=False
)

pipe_unconstrained = Pipeline([
    ('preprocessor', glm_categorizer),
    ('model', cv.best_estimator_)
])

print("Creating Unconstrained Explainer")
explainer_unconstrained = dx.Explainer(
    pipe_unconstrained,              
    df_train[predictors],           
    y_train_t,
    label="Unconstrained LGBM",
    verbose=False
)

# Compute the Marginal Effects (Model Profiles)
print("Calculating Profiles")
pdp_constrained = explainer_constrained.model_profile(type='partial')
pdp_unconstrained = explainer_unconstrained.model_profile(type='partial')

# Plot Comparison
pdp_constrained.plot(pdp_unconstrained, variables=["BonusMalus"])

# Plot All Features
pdp_constrained.plot(pdp_unconstrained)

# %%
# PS4 Ex5
observation = df_test.iloc[[0]][predictors]
#Taking only a subset, because it was taking too long for the whole dataset
background_data = df_train[predictors].sample(n=2000, random_state=42)

explainer_lgbm = dx.Explainer(
    cv_constrained.best_estimator_, 
    background_data, 
    y_train_t.loc[background_data.index],
    label="Constrained LGBM",
    verbose=False
)

explainer_glm = dx.Explainer(
    model_pipeline, 
    background_data, 
    y_train_t.loc[background_data.index],
    label="GLM",
    verbose=False
)

print("Calculating SHAP values...")
shap_lgbm = explainer_lgbm.predict_parts(observation, type="shap", B=25)
shap_glm = explainer_glm.predict_parts(observation, type="shap", B=25)

# Plot Comparison
shap_lgbm.plot(shap_glm)

# %%
