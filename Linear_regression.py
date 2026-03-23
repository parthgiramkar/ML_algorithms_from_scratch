import pandas as pd
import numpy as np

class linear_regression :


# USing simple_Normal Equation

    def normal_equation(self , x , y ) :                

        theta = []                       # o/p matrix containing _bias,weights(depends-on,no.of features_in_i/p-matrix)

# so_for b,w  we_need-set to intially one(constant-value) with same no.of samples & onecol
        ones= np.ones( ( len(x),1) )       

        x , y = np.array(x) , np.array(y)            # changed_to_numpy to_perform_operations
        x = np.concatenate((ones,x) , axis=1)       # concatenate-colnwise

        theta = np.matmul(x.T , x)                #  with transpose ,bias_gets always multplied_with const-1
        det = np.linalg.det(theta) 

        if det != 0 :                            # can perform_inverse_operation

            theta = np.linalg.inv(theta) @ x.transpose() @ y
            return theta.flatten()            # return as_single_list
        
        else :
            return "Matrix is singular ,cant use Normal Equation" 
        


# USing gradient_descent

    def gradient_descent(self , x , y , alpha ,  iterations  ) :

# without using numpy  - method-slower as need to iterate_for each row

        # m = x.shape[1]                # no.of_indep_features
        # b , wlist =  0 , [0]*m 

        # for k in range( iterations) :

        #     bsum , wsum  = 0 , [0]*m 

        #     for i in range(len(x)) :                   # same len(rows)_in y_train also

        #         x1 = x.iloc[i].tolist()
        #         y1 = y.iloc[i].tolist()
                
        #         pred = b                # pred_on updated bias&w , and so that-b not gets updated_for every weight
        #         for j in range(m) :
        #             pred += wlist[j]*x1[j]              # pred(y_pred) = w1x1+w2x2 ...... wnxn + b  

        #         error = y1-pred

        #         bsum += (error)          
        #         for j in range(m)  :        # summation_of weights_error

        #             wsum[j] += x1[j]*error
            
        #     db = -2*(bsum)/len(x)        #  taken derivative w.r.t to b    - b_gradient
        #     b  = b - alpha*db

        #     for i in range(m) :           # containing weight_for_each_individual_feature

        #         dw = -2*(wsum[i])/len(x) 
        #         wlist[i] = wlist[i]- alpha*dw

        # return b,wlist

# Using Numpy                 iterating over_an_np.array()- easier-as_compared_with_pandas_DF
     

        x , y = np.array(x) , np.array(y)
        y = y.reshape( (-1,1))              #  making single_list to coln-vector for subtraction 
        ones = np.ones( (len(x),1) )       # otherwise_  it_will_treat_bias as one_ofthe_weight

        x = np.concatenate( (ones,x) ,axis=1)        # concatenate-colnwise

        theta = np.zeros( (len(x[0]) , 1) )         # initilased_as 0 for b,w and only one col ,rows=no.of-features

        for i in range(iterations) :
            
            pred =  x @ theta                            # eqn yi = wixi + b ,  
            error  = pred - y 

            gradient = 2*(np.matmul(x.T , error))/len(x)                # summmation_part in calc_derivation_obtained by matrix-transposition

            theta = theta - (alpha* gradient)

        return theta.flatten()


# Comparing with the standard sklearn library

    def sklearn_lin_regr(self,x,y) :

        from sklearn.linear_model import LinearRegression
        lr = LinearRegression()

        lr.fit(x,y)
        return lr.intercept_ , lr.coef_                # biasand weights



if __name__ == "__main__" :


    df = pd.read_csv(r'C:\Users\impar\Videos\Deep-ML\Machine Learning\Classification & Regression Techniques\o.csv')

    X = df.iloc[:,:-1]                  # containing all thdf's feature_cols
    Y =df.iloc[:,-1]        # containing label/op coln
    # print(X) 
    #print(Y.to_frame())

    w, b = 0 , 0                        # intialised to zero
    alpha , iterations = 0.001 , 3000
    obj = linear_regression()
    print(f"Linear Regression using normal equation - {obj.normal_equation(X ,Y)}")
    nm = obj.normal_equation(X ,Y)
    

    # w_list = [0]*X.shape[1]       # intialse-to zero of size no.of feat_col's
    # for i in range(iterations) :
    #      w , b = obj.gradient_descent(X , Y ,w_list,b ,alpha )

    #print(f"Linear Regression using gradient descent(python version) - {obj.gradient_descent(X , Y ,alpha,iterations)}")
    print(f"Linear Regression using gradient descent(numpy version) - {obj.gradient_descent(X , Y ,alpha,iterations )}")
    gd = obj.gradient_descent(X , Y ,alpha,iterations )



    print(f"Linear Regression using Sklearn - {obj.sklearn_lin_regr(X,Y)}")
    sk = obj.gradient_descent(X , Y ,alpha,iterations )

    from sklearn.linear_model import LinearRegression
    sk_model = LinearRegression()
    sk_model.fit(X, Y)



    # Visulation using Matplotlib

    
    import matplotlib.pyplot as plt

    X = df.iloc[: , :-1].values            # in coln_vector_form
    Y = df.iloc[:,-1].values
    
    X = np.array(X).reshape( (-1,1))
    ones = np.ones( (len(X),1))
    x_plot = np.concatenate( (ones,X) , axis=1)         # asneed-to_matmul with_bias&W

    y_nm = x_plot @ nm                    # predicted pricesfor inp_features     
    y_gd = np.matmul(x_plot , gd)
    y_sk = sk_model.predict(X)              # handles bias internally_no_needof_concat

    plt.scatter(df['hours'],df['scores'],color='black',label='Actual Data')              # scatter_draw_points_on graph
    
    plt.plot(X , y_nm , color="blue",linestyle = ":",label="Normal Equ")              # plot-continuos_str_line
    plt.plot(X , y_gd , color="green",label="Gradient Descent")
    plt.plot(X , y_sk , color="red",linestyle = "--", label="Scikit learn")

    plt.title("Prediction Comparsion")
    plt.xlabel("Hours Studied")
    plt.ylabel("Score achieved")
    plt.legend()
    plt.show()
    

# Formula - theta = (X^T X)^{-1} X^T y  for using-linear_equation