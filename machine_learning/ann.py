import numpy as np
import matplotlib.pyplot as plt
import pickle

def sigmoid(x, derivative=False):
    if derivative:
        # Derivative of sigmoid: σ(x) × (1 − σ(x))    ← more efficient form
        # But the written form is mathematically equivalent
        return np.exp(-x) / ((1 + np.exp(-x)) ** 2)
    else:
        return 1 / (1 + np.exp(-x))

def softmax(x, derivative=False):           # fixed: removed broken "np="
    shifted_exp = np.exp(x - np.max(x))     # better numerical stability
    func = shifted_exp / np.sum(shifted_exp, axis=-1, keepdims=True)  # axis for safety
    if derivative:
        return func * (1 - func)            # element-wise Jacobian diagonal for single-class case
    else:
        return func

# Generate data
x = np.arange(-10, 10, 0.2)

# Plot
plt.figure(figsize=(9, 5))
plt.plot(x, sigmoid(x), color='red', label='sigmoid(x)')
plt.plot(x, sigmoid(x, derivative=True), color='blue', label='sigmoid′(x)')
plt.plot(x, softmax(x, True), color='green', label='softmax′(x)')
plt.title("Sigmoid & its derivative")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()









def cross_Entropy(y,o):
    loss = -np.dot(y,np.log(o)) - np.dot((1-y),np.log(1-o))
    return loss

print(cross_Entropy(1,0.9))











from sklearn.datasets import load_digits
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

x = load_digits()['data']
y = load_digits()['target']

def oneHot(y):
    size = max(y)+1
    result = []
    
    for value in y:
        sample = list(np.zeros(size))
        sample[value] = 1
        result.append(sample)
    return np.array(result)

x = (x/255).astype('float32')
y = oneHot(y)




trainX,testX,trainy,testy = train_test_split(x,y,shuffle=True,test_size=0.3,random_state=42)


idx = 50

sample = trainX[idx].reshape(8,8)
plt.figure(figsize=(1,1))
plt.imshow(sample, cmap='gray_r')

print('Label: ',np.argmax(trainy[idx]))










def MLP_weights(input_size,output_size):
    input_layer = input_size
    hidden_layer1 = 128
    hidden_layer2 = 64
    output_layer = output_size

    weights={
        'layer1_w': np.random.randn(hidden_layer1,input_layer),
        'layer2_w': np.random.randn(hidden_layer2,hidden_layer1),
        'layer3_w': np.random.randn(output_layer,hidden_layer2),
    }

    return weights

def feed_forward(x, weights):
    net={}
    net['input'] = x   # 'input'
    net['linear1'] = np.dot(weights['layer1_w'],net['input'])
    net['active_func1'] = sigmoid(net['linear1'],False)
    #net['hidden1_layer'] = hidden2_layer
    net['linear2'] = np.dot(weights['layer2_w'],net['active_func1'])
    net['active_func2'] = sigmoid(net['linear2'],False)
    # hidden2_layer -> output_layer
    net['linear3'] = np.dot(weights['layer3_w'],net['active_func2'])
    net['output'] = softmax(net['linear3'],False)
    
    return net


"""
def feed_backward(x,y,weights,lr=0.05):
    net = feed_forward(x,weights)
    #Calculate Derivatives
    net['derivative_output'] = net['output']-y
    net['derivative_hidden_2'] = np.dot(net['derivative_output'],weights['layer3_w']) * softmax(net['linear2'],True)
    net['derivative_hidden_1'] = np.dot(net['derivative_hidden_2'],weights['layer2_w']) * sigmoid(net['linear1'],True)
    
    #Update the weights
    net['update_layer3_w'] = np.outer(net['derivative_output'],net['active_func2'])
    net['update_layer2_w'] = np.outer(net['derivative_hidden_2'],net['active_func1'])
    net['update_layer1_w'] = np.outer(net['derivative_hidden_1'],net['input'])
    
    weights['layer3_w'] -= lr * net['update_layer3_w']
    weights['layer2_w'] -= lr * net['update_layer2_w']
    weights['layer1_w'] -= lr * net['update_layer1_w']
    
    return net
input_size=len(trainX[0])
output_size = len(trainy[0])

model_weights = MLP_weights(input_size,output_size)
net = feed_backward(trainX[0],trainy[0],model_weights,0.005)
np.argmax(net['output'])
np.argmax(trainy[0])






a = np.ones((1,2))
a[0][0] = 1
a[0][1] = 2
# [[1,2]]

b = np.zeros((2,1))
b[0][0] = 3
b[1][0] = 4
# [[3]
#  [4]]

# inner product = 1*3 + 2*4 = 11  [1x1]
np.dot(a,b)

# outer product
# 1*3=3 , 1*4=4
# 2*3=6 , 2*4=8   [2x2]

print(np.outer(a,b))




print("***** Training Stage *****")

epochs = 20
lr = 0.005
input_size = len(trainX[0])
output_size = len(trainy[0])

#Initialize the weights
model_weights = MLP_weights(input_size,output_size)

for e in range(epochs):
    print('epoch: ',e)
    records = len(trainX)
    loss=0
    correct_count=0
    for idx in range(len(trainX)):
        net = feed_backward(trainX[idx],trainy[idx],model_weights,lr)
        loss += cross_Entropy(trainy[idx],net['output'])
        if np.argmax(trainy[idx]) == np.argmax(net['output']):
            correct_count+=1
    print('Loss: ',round(loss/records,4), ' Accuracy : ', round(correct_count/records,4))
print('------')



pickle.dump(model_weights,open('C:\\Users\\DELL\\Downloads\\Artifical_Intelligence\\digit_weights.h5', 'wb'))"""

weights = pickle.load(open('C:\\Users\\DELL\\Downloads\\Artifical_Intelligence\\digit_weights.h5', 'rb'))

print(weights)








def predict(sample,weights):
    s = sample.reshape(8,8)
    plt.figure(figsize=(1,1))
    plt.imshow(s, cmap='gray_r')
    net = feed_forward(sample,weights)
    value = np.argmax(net['output'])
    print('Label: ',value)

predict(testX[10], weights)   # sample first, then weights