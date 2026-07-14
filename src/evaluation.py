from sklearn.metrics import mean_squared_error,r2_score
import numpy as np

def evaluate(model,X,y):
    p=model.predict(X)
    return {
        "RMSE":float(np.sqrt(mean_squared_error(y,p))),
        "R2":float(r2_score(y,p))
    }
