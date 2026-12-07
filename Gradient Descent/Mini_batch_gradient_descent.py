import numpy as np
import pandas as pd


class mini_batchgd :

    def minigd_withoutnp(self,X) :

# without_using_numpy

        col = X.shape[1]
        b , wlist  = 0 , [0]*col 
        
        for i in range(epochs) :

            ypred , bsum , wsum  = 0 ,0 , [0]*col
            fd = df.sample(frac=1)
            x_shuff = fd.iloc[:, :-1]
            y_shuff = fd.iloc[: ,-1]

            for k in range(0 , len(X) , batch_size) :

                x = x_shuff[k:k+batch_size]
                y = y_shuff[k:k+batch_size]
                
                for m in range(len(x)) :            # probably_batch_size

                    x1 = x.iloc[m].tolist()
                    y1 = y.iloc[m].tolist()

                    ypred = b

                    for j in range(col) :
                        ypred += wlist[j] * x1[j]

                    error = ypred - y1
                    bsum += error                               # just summation - ypred- y

                    for j in range(col) :
                        wsum[j] += error * x1[j]                     # summation_part - xi(error)


                db = (bsum*2)/len(x)                # updation_occur after_entirebatch_size_iteration
                b = b - alpha*db

                for j in range(col) :

                    dw = (wsum[j]*2)/len(x)
                    wlist[j] = wlist[j] - alpha*dw

        return  b , wlist



    def minigd_withnp(self ,X) :

        x  = np.array(X)
        y = np.array(Y)
        y = y.reshape(-1,1)

        bias=np.ones( (len(X),1) )
        x = np.concatenate( (bias,x),axis=1 )
        theta = np.zeros( (x.shape[1],1))
        

        for i in range(epochs) :

# Shuffled the datset
            index = np.arange(0,len(X))
            np.random.shuffle(index)                # the index got randomised before splitting into batches

            x_shuffl = x[index]
            y_shuffl = y[index]
            #print(x_shuffl,y_shuffl)


            for j in range(0,len(X) , batch_size) :          # batch-wise iterations

                x1 = x_shuffl[j:j+batch_size]
                y1 = y_shuffl[j:j+batch_size]

                ypred = x1 @ theta
                error = ypred - y1
                
                gradient = (x1.T @ error)*2/len(x1)          # dividing batch-size

                theta = theta - alpha*gradient

        return  theta
    

if __name__ == "__main__"   :


    df = pd.read_csv('o.csv')
    X = df.iloc[: , :-1]
    Y = df.iloc[: , -1]

    b , w , alpha , epochs  = 0 ,0 , 0.001 , 3000
    batch_size = 5
    obj = mini_batchgd()

    print(f"Mini_batch Gradient Descent(numpy version) - {obj.minigd_withnp(X)}")
    print(f"Mini_batch Gradient Descent(without numpy) - {obj.minigd_withoutnp(X)}")




# VISULAISING AGANIST THE STANDARD LIBRARY sklearn SGDREGRESSOR


    from sklearn.linear_model import SGDRegressor
    sgd = SGDRegressor(
        loss="squared_error",learning_rate='constant', eta0=0.001 ,                    
        max_iter=3000 , shuffle=True ,random_state=42
        ,fit_intercept=True                                                 # Automatically_creates bias
    )

    x  = np.array(X) 
    y = np.array(Y).reshape(-1,1)
    for i in range(epochs) :

        index = np.arange(0,len(X))
        np.random.shuffle(index)

        x_shuffl = x[index]
        y_shuffl = y[index]

        for j in range( 0 , len(X) , batch_size) :

            x1 = x_shuffl[j:j+batch_size]
            y1 = y_shuffl[j:j+batch_size]
                                            # .fit() notused_as_it_earises memory ,we want for contin.learning to occur 
            sgd.partial_fit(x1,y1.flatten())                    # it_expects y_in 1D format and updates weights (cont.learning)


    y_lib_sgd = sgd.predict(X)                   # prediction of SGDRegressor


# prediction on scratch_version
    ones = np.ones( (len(X),1) )
    x_plot = np.concatenate( (ones,x) , axis= 1)

    mingd = obj.minigd_withnp(X)
    y_minigd = x_plot  @ mingd                            # prediction on the actual_values-using calcauted w & b






    import matplotlib.pyplot as plt
    plt.scatter( df['hours'] , df['scores'] , color ="black" , label = "Actual data")
    plt.plot( x , y_lib_sgd , color='red',label = 'Sklearn SGD')
    plt.plot( x ,  y_minigd , color = 'green',label = "MY MINI_GD" , linestyle = '--')
    
    plt.title("Prediction analysis of MINI_BATCH_GD")
    plt.xlabel("Hours Studied")
    plt.ylabel("Score achieved")

    plt.legend()
    plt.show()



# without shuffling , but for large_datasets not recommmended practise
    
# def minigd_withnp(self,X) : 

#         x  = np.array(X)
#         y = np.array(Y)
#         y = y.reshape(-1,1)

        
#         print(x,y)

#         bias = np.ones(  (len(X),1 ))                             # for_bias-so_asto not consider_it asone ofthe_feature
#         x = np.concatenate( (bias,x),axis=1 )                  # 1-colnwise
 
#         theta = np.zeros( (x.shape[1],1) )                                 # no.of features(col)
          
#         for i in range(epochs) :

#             for j in range(0 , len(X) , batch_size) :                  

#                 end = j + batch_size

#                 x1  = x[j:end]
#                 y1 = y[j:end]

#                 ypred =  x1 @ theta                                       # equ - mx+b
#                 error = ypred - y1

#                 gradient = 2*( np.matmul( x1.T , error))/len(X)

#                 theta = theta - alpha*gradient


#         return theta