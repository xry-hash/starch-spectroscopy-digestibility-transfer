import numpy as np
import pandas as pd

def generate_data(n=600, seed=42):
    rng=np.random.default_rng(seed)
    s1=rng.normal(size=n)
    s2=rng.normal(size=n)
    crystal=rng.uniform(.2,.9,n)
    protein=rng.uniform(0,1,n)
    process=rng.uniform(0,1,n)

    y=0.5*(1-crystal)+0.25*s1-0.2*protein+0.15*process+0.1*np.sin(s2)
    y+=rng.normal(0,.05,n)

    return pd.DataFrame({
        "spectral_feature_1":s1,
        "spectral_feature_2":s2,
        "crystallinity":crystal,
        "protein_interaction":protein,
        "processing_index":process,
        "digestibility":y
    })
