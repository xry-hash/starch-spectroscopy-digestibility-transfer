from src.data_generator import generate_data
from src.baseline import build_model as baseline
from src.model import build_model
from src.evaluation import evaluate
from sklearn.model_selection import train_test_split

df=generate_data()
X=df.drop(columns=['digestibility'])
y=df['digestibility']

X1,X2,y1,y2=train_test_split(X,y,test_size=.25,random_state=42)

m1=baseline()
m2=build_model()

m1.fit(X1,y1)
m2.fit(X1,y1)

print(evaluate(m1,X2,y2))
print(evaluate(m2,X2,y2))
