import numpy as np 

class conv2d :

    def forward_pass(self , input_vol: np.ndarray, weights_vol : np.ndarray, padding: int, stride: int) :
        

# Getting the height and width of given i/p_matrix_and kernel  
       
        chann_ip , inp_height , inp_width = input_vol.shape
        num_filters , chann_weight , weights_height , weights_width = weights_vol.shape
        
# Calc. o/p matrix shapes

        op_shape_height = int( ( inp_height + 2*padding -  weights_height ) / stride)  + 1
        op_shape_width = (inp_width + 2*padding - weights_width ) // stride + 1 


# outputs feature_map for each weights - i.e no.of filters given ,here=2
        op_matrix = np.zeros( (num_filters , op_shape_height , op_shape_width) )
        print(op_matrix.shape)



#  Input matrix after padding - 
# so ,here on channel no_need ,of padding before and after,so(0,0)
# Dimension 1 (Height) =  (1, 1) -> Pad the top and bottom , Dimension 2 (Width): (1, 1) -> Pad the left and right

        padded_ip = np.pad(input_vol  , pad_width = ( (0,0) , (padding,padding) , (padding,padding) ) ,
                    mode='constant' , constant_values=0 )                                       # by_default - 0(const_value)  
        
        print(padded_ip) 
        print(padded_ip.shape)
        print(weights_vol.shape)


# Performing operation , by sliding weights over entire Padded_ip , no.of filters times
        n_filter , row , col = op_matrix.shape

        for n in range(num_filters) :

            f_i = weights_vol[n]               # extracting nth_kernels/weights 
            for i in range(row) :  

                for j in range(col) :

                    ans = padded_ip[: , i*stride : i*stride + weights_height, j*stride : j*stride + weights_width ]   

                    res = ans * f_i
                    op_matrix[n][i][j] = np.sum(res)
        
        return op_matrix





if __name__ == "__main__" :


    np.random.seed(5)

# its std.RGB image,as 3channels are_present , of size 5 X 5 

    input_image = np.random.randint( 0,10 , (3,5,5))


# 3 channels same as i/p img(must match) , with 2filters i.e 2 feature maps for img
# 2 Filters, 3 Channels each, 3x3 size
    filters = 2
    weights = np.random.randint(0,2 , (filters,3,3,3) )

    print(input_image , input_image.shape)
    print(weights)

    fd = conv2d()

    feature_maps = fd.forward_pass(input_image , weights , padding = 1 , stride = 2)
    print(f"Feature Map1 - {feature_maps[0]}")
    print(f"Feature Map2 - {feature_maps[1]}")


















# SINGLE LAYER FEATURE MAP

"""
import numpy as np


def conv2d_multichannel(input_vol: np.ndarray, kernel_vol : np.ndarray, padding: int, stride: int)  : 
      

# Getting the height and width of given i/p_matrix_and kernel 
  
    chann_ip , ip_height , ip_width = input_vol.shape
    chann_kernel , kernel_height , kernel_width = kernel_vol.shape


# Calc. o/p matrix shapes
    op_shape_height = int( ( ip_height + 2*padding -  kernel_height) / stride)  + 1
    op_shape_width = (ip_width + 2*padding - kernel_width ) // stride + 1 


# intialising with zeros 
    op_matrix = np.zeros( (op_shape_height,op_shape_width) )
    print(op_matrix)


#  Input matrix after padding - 
# so ,here on channel no_need ,of padding before and after,so(0,0)
# Dimension 1 (Height) =  (1, 1) -> Pad the top and bottom , Dimension 2 (Width): (1, 1) -> Pad the left and right

    padded_ip = np.pad(input_vol , pad_width = ( (0,0) , (padding,padding) , (padding,padding) ) ,
                mode='constant' , constant_values=0 )                           # by_default - 0(const_value)  
     
    print(padded_ip) 
    print(padded_ip.shape)
    print(kernel_vol.shape)

# Performing operation , by sliding kernel over entire Padded_ip
    row , col = op_matrix.shape

    for i in range(row) :

        for j in range(col) :                             #  array[chann_start:chann_end , row_start : row_end , col_start : col_end]

            ans = padded_ip[ :, i*stride : i*stride + kernel_height , j*stride : j*stride + kernel_width]    
            
            res= ans * kernel_vol                           # element-wise multpl.
            op_matrix[i][j] = np.sum(res)


    return op_matrix




if __name__ == "__main__":


    # input_matrix = np.array([
    #     [1, 2, 3, 4],
    #     [5, 6, 7, 8],
    #     [9, 10, 11, 12],
    #     [13, 14, 15, 16]
    # ])

    # kernel = np.array([
    #     [1, 0],
    #     [-1, 1]
    # ])

    np.random.seed(5)

# channel = 3 for RGB img , and taking 5 X 5 matrix

    input_image = np.random.randint( 0 , 10 , size = (3,5,5) )        # returns random integers from low_to high (exclusive)

# chann_img and kernel_chann must match , here = 3 ,so that each_feature-is_covered

    kernel = np.random.randint( 0, 2 , (3,3,3) )                

    print(input_image)   
    print(kernel)

    padding = 1
    stride = 2

    print(f"{conv2d_multichannel(input_image,kernel,padding,stride)}")                                      """




# Output Matrix Formula - 

# Output Height = [ (H + 2P - K_H) / S ] + 1
# Output Width  = [ (W + 2P − K_W) / S ]  + 1





