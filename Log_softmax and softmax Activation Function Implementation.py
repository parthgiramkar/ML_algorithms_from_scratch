import numpy as np

class softmax :

    def log_sofmax(self,input) :

        ip = np.array(input)
        max_value = np.max(ip,axis=1 , keepdims=True)   # max_val_across_row

        print(max_value)
        shifted_ip =  ip - max_value            # avoids_exponent_valto_explode/crash
        print(shifted_ip)

        exp_value = np.exp(shifted_ip)
        print(exp_value)

        summ = np.sum(exp_value , axis=1, keepdims=True)
        print(summ)
        prob =  shifted_ip - np.log( summ )
        return  np.round(prob,4)
    

    def softmax_activation(self,input) :

        ip = np.array(input)
        max_value = np.max(ip,axis=1,keepdims=True)     # axis=1 ,max_valacross_each_sample_ROW ,keepdims-Withthis_result will broadcast correctly against -i/p_array

        shift_ip = ip - max_value

        exp_val = np.exp(shift_ip)

        print(shift_ip)
        print(max_value)
        print(exp_val)

        ans = exp_val / np.sum(exp_val , axis=1,keepdims=True)
        return np.round(ans,4)



if __name__ == "__main__" :

    input = [
        [1,2,3],
        [1000,1002,1005],
        [-4,5,-16]
    ]

    softy = softmax()
    print(f"Probabilites after applying softmax_activation function - {softy.softmax_activation(input)} ")

    print(f"Probabilites after applying log softmax function - {softy.log_sofmax(input)}")