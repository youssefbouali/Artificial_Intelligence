# -*- coding: utf-8 -*-

import numpy as np
from tqdm import tqdm

# Activation functions

def sigmoid(value, derivative=False):
    if derivative:
        return value * (1-value)
    else:
        return 1/(1+np.exp(-value))

def tanh(value, derivative=False):
    if derivative:
        return 1-value ** 2
    else:
        return np.tanh(value)

def init_weights(input_size, output_size):
    return np.random.uniform(1, -1, (output_size, input_size))

def softmax(value):
    return np.exp(value) / np.sum(np.exp(value))

def oneHotEncoder(character, length, char_idx):
    vector = np.zeros((length,1))
    vector[char_idx[character]] = 1

    return vector

# LSTM

class LSTM:
    def __init__(self, input_size, hidden_size, output_size, num_epochs, learning_rate):
        self.lr = learning_rate
        self.hidden_size = hidden_size
        self.epochs = num_epochs

        # Forget Gate:
        self.wf = init_weights(input_size, hidden_size)
        self.bf = np.zeros((hidden_size, 1))

        # Input Gate:
        self.wi = init_weights(input_size, hidden_size)
        self.bi = np.zeros((hidden_size, 1))

        # Candidate Gate:
        self.wc = init_weights(input_size, hidden_size)
        self.bc = np.zeros((hidden_size, 1))

        # Output Gate:
        self.wo = init_weights(input_size, hidden_size)
        self.bo = np.zeros((hidden_size, 1))

        # Final -y- Gate:
        self.wy = init_weights(hidden_size, output_size)
        self.by = np.zeros((output_size, 1))

    def reset(self):
        self.concat_input = {}
        self.forget_gate = {}
        self.input_gate = {}
        self.candidate_gate = {}
        self.output_gate = {}
        self.outputs = {}

        self.hidden_states = {-1: np.zeros((self.hidden_size, 1))}
        self.cell_states = {-1: np.zeros((self.hidden_size, 1))}

    # Forward
    def forward(self, inputs):
        self.reset()
        outputs = []

        for t in range(len(inputs)):
            self.concat_input[t] = np.concatenate((self.hidden_states[t-1], inputs[t]))

            self.forget_gate[t] = sigmoid(np.dot(self.wf, self.concat_input[t]) + self.bf)
            self.input_gate[t] = sigmoid(np.dot(self.wi, self.concat_input[t]) + self.bi)
            self.candidate_gate[t] = tanh(np.dot(self.wc, self.concat_input[t]) + self.bc)
            self.output_gate[t] = sigmoid(np.dot(self.wo, self.concat_input[t]) + self.bo)

            self.cell_states[t] = self.forget_gate[t] * self.cell_states[t-1] + self.input_gate[t] * self.candidate_gate[t]
            self.hidden_states[t] = self.output_gate[t] * tanh(self.cell_states[t])

            # ✅ الإصلاح هنا
            self.outputs[t] = np.dot(self.wy, self.hidden_states[t]) + self.by
            outputs.append(self.outputs[t])

        return outputs


    #Backward
    def backward(self, inputs, errors):
        d_wf, d_wi, d_wc, d_wo, d_wy = 0, 0, 0, 0, 0
        d_bf, d_bi, d_bc, d_bo, d_by = 0, 0, 0, 0, 0

        dh_next, dc_next = np.zeros_like(self.hidden_states[0]), np.zeros_like(self.cell_states[0])

        for t in reversed(range(len(inputs))):
            # Final gate : Errors : Derivatives weights & Biases
            d_wy += np.dot(errors[t], self.hidden_states[t].T)
            d_by += errors[t]

            # hidden state error
            d_hs = np.dot(self.wy.T, errors[t]) + dh_next

            # Output gate : Errors : Derivatives weights & Biases
            d_o = tanh(self.cell_states[t]) * d_hs * sigmoid(self.output_gate[t], True)
            d_wo += np.dot(d_o, inputs[t].T)
            d_bo += d_o

            # cell state error
            d_cs = tanh(tanh(self.cell_states[t]), True) * self.output_gate[t] * d_hs + dc_next


            # Input gate :: Errors : Derivatives weights & Biases
            d_i = d_cs * self.candidate_gate[t] * sigmoid(self.input_gate[t], True)
            d_wi += np.dot(d_i, inputs[t].T)
            d_bi += d_i

            # Candidate gate :: Errors : Derivatives weights & Biases
            d_c = d_cs * self.input_gate[t] * tanh(self.candidate_gate[t], True)
            d_wc += np.dot(d_c, inputs[t].T)  # Fixed: changed d_i to d_c
            d_bc += d_c

            # Forget gate :: Errors : Derivatives weights & Biases
            d_f = d_cs * self.cell_states[t-1] * sigmoid(self.forget_gate[t], True)
            d_wf += np.dot(d_f, inputs[t].T)
            d_bf += d_f

            d_input = np.dot(self.wf.T, d_f) + np.dot(self.wi.T, d_i) + np.dot(self.wc.T, d_c) + np.dot(self.wo.T, d_o)

            dh_next = d_input[:self.hidden_size, :]
            dc_next = self.forget_gate[t] * d_cs
        for value in (d_wf, d_wi, d_wc, d_wo, d_wy, d_bf, d_bi, d_bc, d_bo, d_by):
            np.clip(value, -1, 1, out=value)

        self.wf += d_wf * self.lr
        self.wi += d_wi * self.lr
        self.wo += d_wo * self.lr
        self.wc += d_wc * self.lr
        self.wy += d_wy * self.lr

        self.bf += d_bf * self.lr
        self.bi += d_bi * self.lr
        self.bo += d_bo * self.lr
        self.bc += d_bc * self.lr
        self.by += d_by * self.lr


    def train(self, x, y):
        x = [oneHotEncoder(character, char_size, char_indx) for character in x]

        for epoch in tqdm(range(self.epochs)):
            prediction = self.forward(x)

            errors = []
            for indx in range(len(prediction)):
                errors += [-softmax(prediction[indx])]
                errors[-1][char_indx[y[indx]]] += 1

            self.backward(self.concat_input, errors)


    def generate(self, start_text, length=100):
        x = [oneHotEncoder(c, char_size, char_indx) for c in start_text]

        self.forward(x)
        output = start_text

        last_input = x[-1]

        for _ in range(length):
            pred = self.outputs[len(x)-1]
            prob = softmax(pred).reshape(-1)

            idx = np.random.choice(range(char_size), p=prob)
            char = indx_char[idx]

            output += char

            new_input = oneHotEncoder(char, char_size, char_indx)
            x.append(new_input)

            self.forward(x)

        return output

        return output
    def test(self, x, y):
        x = [oneHotEncoder(character, char_size, char_indx) for character in x]
        predicts = self.forward(x)
        accuracy = 0
        output = ' '

        for indx in range(len(predicts)):
            y_predict = indx_char[np.random.choice(range(char_size), p=softmax(predicts[indx]).reshape(-1))]
            output += y_predict

            if y_predict == y[indx]:
                accuracy += 1

        print('True Value: ', y)
        print('Predicted Value: ', output)
        print('Accuracy: ', round(accuracy*100 / len(output),2),'%')

### Load data:

dataset = open('/content/shakespeare4.txt','r').read()

chars = set(dataset)
char_size = len(chars)
dataset_size = len(dataset)

print('Data Size: ', dataset_size, 'Chars Size: ', char_size)

char_indx = {c:i for i,c in enumerate(chars)}
indx_char = {i:c for i,c in enumerate(chars)}

train_x, train_y = dataset[:-1], dataset[1:]

hidden_size = 25
input_size = char_size + hidden_size
output_size = char_size
num_epochs = 1000
learning_rate = 0.05

lstm = LSTM(input_size, hidden_size, output_size, num_epochs, learning_rate)

lstm.train(train_x, train_y)

lstm.test(train_x,train_y)

print(lstm.generate("What is AI?", 200))