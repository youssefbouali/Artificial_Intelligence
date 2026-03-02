import numpy as np
import matplotlib.pyplot as plt

def generate_data(samples,degree,range_value):
    def generate_polynomial(x,a):
        return sum([ a[i] * x**i for i in range(len(a)) ])
    x =np.random.uniform(-10,10,samples)
    a = [np.random.uniform(-range_value,range_value) for _ in range(degree +1)]
    y = [ generate_polynomial(x[i],a)  for i in range(samples)]
    mean =0
    std =100
    noise = np.random.normal(mean,std,samples)
    y = np.add(y,noise)
    return x,y

degree = 3
x,y = generate_data(300,degree,10)

plt.scatter(x,y,s=2)
plt.show()


train_x , train_y = np.array(x[:len(x)-75]),np.array(y[:len(y)-75])
test_x , test_y = np.array(x[len(x)-75:]),np.array(y[len(y)-75:])
print('Training Data: {} \nTesting Data: {}'.format(len(train_x),len(test_x)))



weights = [np.random.random() for _ in range(degree +1)]





def update_weights(x,y,degree):
    A_inv = np.linalg.inv(np.array(
        [[sum(np.power(x,k)) for k in range(j,1+degree +j)] for j in range(1+degree)]
    ))
    y = np.array([sum(y* np.power(x,k)) for k in range(1+degree)])
    return np.dot(A_inv,y)

def predict(x,w):
    return sum(w[i] * np.power(x,i) for i in range(len(w)))

def drawing(trainx,trainy,trainPredict,testx,testy,testPredict):
    fig,axes = plt.subplots(1,2)
    fig.suptitle(' Polynomial Regression')
    axes[0].scatter(trainx,trainy, s=3, label="True Values")
    axes[0].scatter(trainx,trainPredict, s=2, label="Predictions")
    axes[0].legend()
    axes[0].set_title('Training Data')
    
    axes[1].scatter(testx,testy, s=3, label="True Values")
    plt.show()


W=update_weights(train_x,train_y,degree)

train_predict = predict(train_x, W)
test_predict = predict(test_x, W)

drawing(train_x,train_y,train_predict,test_x,test_y,test_predict)