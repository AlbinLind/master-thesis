import marimo

__generated_with = "0.12.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import Pipeline
    import numpy as np

    import pandas as pd

    df_one = pd.read_csv("./robustness_scores/ft06_robustness_scores.csv")
    df_two = pd.read_csv("./robustness_scores/la01_robustness_scores.csv")
    print(df_two.columns)
    df = pd.concat([df_one, df_two], axis=0)
    X = df.drop(columns=["robustness_score"])
    # Convert to percentage from 0-1 scale
    y = df["robustness_score"] * 100
    print(y.min(), y.max())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Pipeline(steps=[("pf", PolynomialFeatures(degree=2)), ("lr", LinearRegression())])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test.iloc[0].to_numpy().reshape(1, -1))
    print(y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error: {mse}")
    print(np.round(model.named_steps["lr"].coef_, 1))

    # Save the model
    import pickle
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    return (
        LinearRegression,
        Pipeline,
        PolynomialFeatures,
        X,
        X_test,
        X_train,
        df,
        df_one,
        df_two,
        f,
        mean_squared_error,
        model,
        mse,
        np,
        pd,
        pickle,
        train_test_split,
        y,
        y_pred,
        y_test,
        y_train,
    )


if __name__ == "__main__":
    app.run()
