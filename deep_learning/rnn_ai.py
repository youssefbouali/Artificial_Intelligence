# -*- coding: utf-8 -*-

import numpy as np

# shakespeare's Plays & Writings
dataset = open("/content/shakespeare2.txt").read()
#set(dataset.split(' '))
set(dataset.split('\n'))

input_characters = list(set(dataset))

print('The dataset has %d characters in total, composed of %d characters ' % (len(dataset), len(input_characters) ))

char_index = {char: index for index, char in enumerate(np.sort(input_characters))}
index_char = {index: char for index, char in enumerate(input_characters)}

index = char_index['a']

sample = np.zeros((len(input_characters), 1))

sample[index] = 1

sample

hidden_size = 300
seq_length = 26
learning_rate = 1e-2
chars_size = len(input_characters)

#model weights

Wxh = np.random.randn(hidden_size, chars_size)* 0.01
Whh = np.random.randn(hidden_size, hidden_size)* 0.01
Why = np.random.randn(chars_size, hidden_size)* 0.01

bh = np.zeros((hidden_size,1))
by = np.zeros((chars_size,1))

#forward
idx = 0

inputs = [char_index[ch] for ch in dataset[index: index+seq_length ]]
outputs = [char_index[ch] for ch in dataset[index+1: index+1+seq_length ]]

hid_previous = np.zeros((hidden_size,1))

def pass_data_loss(inputs,outputs,hid_previous,input_vector):
    xs={}
    hs={}
    ys={}
    ps={}
    hs[-1]= np.copy(hid_previous)
    loss = 0

    # pass forward
    for step in range(len(inputs)):
        xs[step] = np.zeros((input_vector,1)) # Digital Representation
        xs[step][inputs[step]]=1 # encoding - one-hot

        hs[step]= np.tanh(np.dot(Wxh , xs[step]) + np.dot(Whh, hs[step-1]) + bh) # hidden Layer
        ys[step] = np.dot(Why, hs[step]) + by # Linear output
        # softmax : probability of the next char
        #ps[step] = np.exp(ys[step]) / np.sum(np.exp(ys[step]))
        e = np.exp(ys[step] - np.max(ys[step]))
        ps[step] = e / np.sum(e)

        loss += -np.log(ps[step][outputs[step],0])



    # pass backward
    dWxh, dWhh, dWhy = np.zeros_like(Wxh),np.zeros_like(Whh),np.zeros_like(Why)
    dbh,dby = np.zeros_like(bh),np.zeros_like(by)
    dhid_next = np.zeros_like(hs[-1])

    for step in reversed(range(len(inputs))):
        dy = np.copy(ps[step])
        dy[outputs[step]] -= 1
        dWhy += np.dot(dy,hs[step].T)
        dby+= dy

        dh = np.dot(Why.T,dy) + dhid_next

        dh_activ = (1 - hs[step]*hs[step]) * dh

        dbh += dh_activ

        dWhh += np.dot(dh_activ,hs[step-1].T)
        dWxh += np.dot(dh_activ,xs[step].T)

        dhid_next = np.dot(Whh.T,dh_activ)

        for parameters in [dWxh,dWhh,dWhy,dbh,dby]:
            np.clip(parameters,-5,5,out=parameters)

    return loss,dWxh,dWhh,dWhy,dbh,dby, hs[len(inputs)-1]

loss, dWxh, dWhh, dWhy, dbh, dby, hid_previous = pass_data_loss(inputs, outputs, hid_previous, chars_size)

def sample_text(hidden, char_idx, n):

    chars=[]
    for step in range(n):
        x = np.zeros((chars_size,1)) # Digital Representation
        x[char_idx]=1 # encoding - one-hot

        hidden= np.tanh(np.dot(Wxh , x) + np.dot(Whh, hidden) + bh) # hidden Layer
        y = np.dot(Why, hidden) + by # Linear output
        # softmax : probability of the next char
        p = np.exp(y) / np.sum(np.exp(y))

        chars.append(index_char[char_idx])
        char_idx = np.random.choice(range(chars_size),p=p.ravel())

    return chars

idx = 0
count = 0

mWxh, mWhh, mWby, mbh, mby = np.zeros_like(Wxh),np.zeros_like(Whh),np.zeros_like(Why),np.zeros_like(bh),np.zeros_like(by)
while True:

    if index + seq_length + 1 >= len(dataset) or index == 0:
        index = 0
        hid_previous = np.zeros((hidden_size,1))

    inputs = [char_index[ch] for ch in dataset[index: index+seq_length ]]
    outputs = [char_index[ch] for ch in dataset[index+1: index+1+seq_length ]]

    if count % 100 == 0:
        chars = sample_text(hid_previous,inputs[0],150)
        txt = "".join([ch for ch in chars])
        print("########## \n %s \n ########### \n" % txt)

    loss, dWxh, dWhh, dWhy, dbh, dby, hid_previous = pass_data_loss(inputs, outputs, hid_previous, chars_size)

    if count % 1000 == 0:
        print("Iteration: ", count, " Loss: ", loss)

    for param, dparam, mparam in zip([Wxh,Whh,Why,bh,by],
                                    [dWxh,dWhh,dWhy,dbh,dby],
                                    [mWxh, mWhh, mWby, mbh, mby]):


        #Adapgrad

        mparam += dparam*dparam
        param += -learning_rate * dparam / np.sqrt(mparam+ 1e-8)

    count+=1
    idx+=seq_length