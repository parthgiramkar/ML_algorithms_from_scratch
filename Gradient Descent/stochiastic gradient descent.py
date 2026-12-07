import numpy as np
import pandas as pd

class stochgd :

    def without_np(self) :

# without numpy implementation

        col = X.shape[1]
        b, wlist = 0 , [0]*col

        for i in range(epochs) :

            wsum , bsum , ypred = [0]*col , 0 , 0 
            fd = df.sample(frac=1)

            x_shuffl = fd.iloc[: ,:-1]
            y_shuffl = fd.iloc[:, -1]

            for  k in range(0,len(X) , batch_size) :        # iterating over  size=1

                x = x_shuffl[k:k+batch_size]
                y = y_shuffl[k:k+batch_size]

                for j in range(len(x)) :                    # oper's over_the particular_batchsize-values
                    
                    x1 = x.iloc[j].tolist()
                    y1 = y.iloc[j].tolist()

                    ypred = b
                    for j in range(col) :
                        ypred += wlist[j]*x1[j]               # equ - wixi + b

                    error = ypred - y1
                    bsum += error                

                    for j in range(col) :
                        wsum[j] += x1[j]*error               # summing - x*(error)
                    
                    db = 2*bsum                         # updation_occur_after each row not on_over all batch
                    b = b - db*alpha
                    for j in range(col) :
                        dw = 2*wsum[j]
                        wlist[j] = wlist[j] - alpha*dw
            
        return b,wlist


    def withnp(self) :

        x  = np.array(X)
        y = np.array(Y)
        y = y.reshape(-1,1)

        bias = np.ones( (len(x),1))              

        x = np.concatenate( (bias,x),axis=1)         

        theta = np.zeros( ( len(x[0]) ,1 ) )

        for i in range(epochs) :

            fd = np.arange(0,len(df))
            np.random.shuffle(fd)

            x_shuffl = x[fd]
            y_shuffl = y[fd]

            for j in range(len(x)) :                # iterating over_batch_size(row)=1 and updating weights

                x1 = x_shuffl[j:j+1]
                y1 = y_shuffl[j:j+1]

                ypred = x1 @ theta 
                error = ypred - y1
                
                gradient = (x1.T @ error)*2             # dividing batch-size=1

                theta = theta - alpha*gradient

        return theta
    


if __name__  == "__main__" :


    df = pd.read_csv('o.csv')
    jbo = stochgd()
    X = df.iloc[:,:-1]
    Y = df.iloc[:,-1]
    batch_size=1

    b , w , alpha , epochs  = 0 ,0 , 0.001 , 3000

    print(f"Stochiastic Gradient Descent(numpy version) - {jbo.withnp()}")
    print(f"Stochiastic Gradient Descent(without numpy) - {jbo.without_np()}")


# VISULAISING AGANIST THE STANDARD LIBRARY sklearn SGDREGRESSOR

    import matplotlib.pyplot as mpl
    from sklearn.linear_model import SGDRegressor

    sgd = SGDRegressor(
        loss="squared_error",learning_rate='constant'  ,eta0=0.001 ,                     
        max_iter=3000 , shuffle=True ,random_state=42               # seed_value_set sothat shuffling_order_isfixed
        ,fit_intercept=True                                          # Automatically_creates bias
    )

    sgd.fit(X,Y)

    stoch = jbo.withnp()

    x1 = np.array(X)
    ones = np.ones( (len(X),1) )
    x_plot = np.concatenate( (ones,x1) ,axis=1)



    y_lib_sgd = sgd.predict(X)        # handles bias internally_no_needof_concat 
    y_sgd = x_plot @ stoch

    mpl.scatter(df['hours'] , df['scores'] ,color="black" , label="Actual Data")        # scatter_draw_points_on graph

    mpl.plot(x1 , y_lib_sgd , color = 'red' , label = "sklearn sgd",linestyle = '--')            # plot-continuos_str_line
    mpl.plot(x1, y_sgd , color = 'green' , label = "My SGD")

    mpl.title("Prediction analysis of SGD")
    mpl.xlabel("Hours Studied")
    mpl.ylabel("Score achieved")
    mpl.legend()
    mpl.show()
