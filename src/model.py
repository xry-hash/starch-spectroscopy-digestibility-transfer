from sklearn.ensemble import GradientBoostingRegressor
def build_model():
    return GradientBoostingRegressor(
        n_estimators=150,
        random_state=42
    )
