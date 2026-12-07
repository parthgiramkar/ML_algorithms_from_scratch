import numpy as np
import pandas as pd


class vanilla_gd :

    def gd_withoutnp(self , X ,Y,m,b, epochs) :

# without_using_numpy

        col = X.shape[1]                                # theno.of_features-(col's) 
        
        b , wlist  = 0 , [0]*col 
        for k in range(epochs) :

            bsum , wsum , ypred = 0 , [0]*col , 0
            for i in range(len(X)) :
                
                x = X.iloc[i].tolist()               # as its in df format(pandas)
                y = Y.iloc[i].tolist()
                
                ypred = b                                   # b for all feature
                for j in range(col) :
                    ypred += wlist[j]*x[j]             # ypred = wixi + b            

                error = ypred - y

                bsum += error                               # summation part - (y-ypred)
                for j in range(col) :
                    wsum[j] += x[j]*error                              # summation part - x(y-ypred) 

            db = (bsum)*2/len(X)                        # derivate w.r.t to bias 
            b = b - alpha*db                         # most updated bias

            for j in range(col) :                   # updation doneafter iterating_overentire_batch
                 
                dw = wsum[j]*2/len(X)                            # derivate w.r.t to each indivdual weight
                wlist[j] = wlist[j] - alpha*dw

        return b , wlist
    
#using numpy

    def gd_withnp(self , X ,Y,m,b, epochs) :
        x = np.array(X)        
        y = np.array(Y)

        # print(x.shape)
        # print(x)

    #as y in-listform needto convert in col_vector form for futher_oper's
        y = y.reshape(-1,1)           # the size of vector should be equal to no.of element(-1automatically calc's)
        #print(y)

        bias = np.ones( (len(x),1))              # for the bias to add, else it willconsiderit asone ofthe-weights(feature_col),soto exclude that

        x = np.concatenate( (bias,x),axis=1)         # colnwise concatenation , also now itsvalid shape_to_multiply(same_col) with theta
        #print(x)

        theta = np.zeros( ( len(x[0]) ,1 ) )           # intialising no.of b,m to-0 , where row-representno.of(m) features(including_b,thatwhybias was added)
        #print(theta)

        for i in range(epochs) :

            ypred = x @ theta                                   # ypred  = mixi + b
            error = ypred - y                           # reverse_to move_the negative(in_derivation)

            gradient = 2*(np.matmul(x.T , error) )/len(x)                   
                                                      # in_calculas_the gradient-part_is_our derivative and x_transpose is_our summation
            theta = theta - alpha*gradient                          

            if i%500 == 0 :
                loss = np.mean( ( x @ theta - y)**2  )              # by_default mean=0 , across row
                print(f"Loss at {i}th epoch - {loss}")

        return theta
    

if __name__ == "__main__"  :

    dataframe = pd.read_csv('o.csv')

    x = dataframe.iloc[:,:-1]                   
    y = dataframe.iloc[:,-1]                  
    # print(x,y)
    m , b , epochs , alpha = 0 ,0 , 3000 , 0.001

    obj = vanilla_gd()  

    print(f"Gradient descent(numpy version) - {obj.gd_withnp(x,y,m,b, epochs)}")

    print(f"Gradient descent(without numpy) - {obj.gd_withoutnp(x,y,m,b, epochs)}")




    