import numpy as np
import matplotlib.pyplot as plt

def generate_data(samples,range_value):
    data = np.random.uniform(-10,10,samples)
    def funct (x,a,b):
        return a*x + b
    # a*x + b || m*x+c
    a = np.random.uniform(-range_value,range_value)
    b = np.random.uniform(-range_value,range_value)
    #f(x) = [func(x,a,b) for x in data]
    y = [funct(x,a,b) for x in data]
    mean = 0
    std = 40
    noise = np.random.normal(mean,std,samples)
    y = np.add(y,noise)
    return data,y

x,y = generate_data(300,100)
plt.plot(x,y,'.')
plt.plot(x,0*x+0, c="k")
plt.show()


class LinearRegression:

    def __init__(self,data,labels,lr):
        self.x = data
        self.y = labels
        #Learning rate
        self.lr = lr
        # slope
        self.a=0
        # bias 
        self.b=0
        #Length
        self.n = len(data)

    # prediction
    def predict(self, value):
        return self.a * value + self.b

    # mean square error: loss function
    def mse(self,value):
        return (1/self.n) * np.sum((self.y - self.predict(value))**2)

    # Gradient Descent : Optimization
    def fit(self,epochs):
        for e in range(epochs):
            y_predict = self.predict(self.x)   # ax+b
            # derivatives w.r.t parameters i.e (a,b):
            # -2/n (x*(y_true - y_predict)) i.e. (a,b)
            derivative_a = (-2/self.n)*sum(self.x*(self.y - y_predict))
            # -2/n (y_true - y_predict))
            derivative_b = (-2/self.n)*sum((self.y - y_predict))

            # optimization:
            self.a -= self.lr * derivative_a
            self.b -= self.lr * derivative_b

linear_regression = LinearRegression(x,y,0.001)

plt.plot(x,y,'.')

linear_regression.fit(100)
print('The loss : ',linear_regression.mse(x))
plt.plot(x,linear_regression.predict(x),c='k')

plt.show()