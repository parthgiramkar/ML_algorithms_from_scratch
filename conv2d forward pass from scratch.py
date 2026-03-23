import numpy as np

class conv2d :

    def forward_pass(self , input_vol: np.ndarray, weights_vol : np.ndarray, bias : np.ndarray , padding: int, stride: int)  :


# Getting the height and width of given i/p_matrix_and kernel  
       
        BATCH_SIZE , chann_ip , inp_height , inp_width = input_vol.shape
        num_filters , chann_weight , weights_height , weights_width = weights_vol.shape
        
# Calc. o/p matrix shapes

        op_shape_height =  ( inp_height + 2*padding -  weights_height ) // stride + 1
        op_shape_width = (inp_width + 2*padding - weights_width ) // stride + 1 


# outputs feature_map for each img - i.e no.of filters given ,here=2
        op_matrix = np.zeros( (BATCH_SIZE , num_filters , op_shape_height , op_shape_width) )
        #print(op_matrix.shape)



#  Input matrix after padding - 
# so ,here on channel no_need ,of padding before and after the images ,so(0,0) and same for batch_size (0,0)
# Dimension 1 (Height) =  (1, 1) -> Pad the top and bottom , Dimension 2 (Width): (1, 1) -> Pad the left and right

        padded_ip = np.pad(input_vol  , pad_width = ( (0,0) , (0,0) , (padding,padding) , (padding,padding) ) ,
                    mode='constant' , constant_values=0 )                                       # by_default - 0(const_value)  
        
        # print(padded_ip) 
        # print(padded_ip.shape)
        # print(weights_vol.shape)


# Performing operation , by sliding weights over entire Padded_ip , no.of filters times
        row , col = op_matrix.shape[2] , op_matrix.shape[3]

        for n in range(BATCH_SIZE) :            # iterating over_the images

            current_image = padded_ip[n]

            for fmp in range(num_filters) :      # iterating over_the feature map of each images

                current_filter = weights_vol[fmp]
                current_bias = bias[fmp]

                for i in range(row) :

                    for j in range(col) :

                        ans = current_image[:  , i*stride : i*stride + weights_height, j*stride : j*stride + weights_width]
                        res = ans * current_filter
                        op_matrix[n][fmp][i][j] = np.sum(res) + current_bias

        return op_matrix



class maxpool :

    def __init__(self):
        self.feat_map = self.feat_map

    def forward_pass(self , feat_matrix : np.ndarray , stride : int , pool_size : int) :

        batch_size , filters , h_in , w_in = feat_matrix .shape

# now shrinked down the feature_map using maxpooling , to pooling_window of size 2X2
        h_out = ( h_in - pool_size ) // stride + 1
        w_out = ( w_in - pool_size ) // stride + 1

        pooled_op = np.zeros( (batch_size , filters , h_out , w_out) )

        for n in range(batch_size) :

            current_img = feat_matrix [n]

            for f in range(filters) :
                for i in range(h_out) :
                    for j in range(w_out) :

                        ans = current_img[ f , i*stride : i*stride + pool_size , j*stride : j*stride + pool_size ]
                        pooled_op[n][f][i][j] = np.max(ans)

        return pooled_op



if __name__ == "__main__" :


    np.random.seed(5)

# its std.RGB image,as 3channels are_present  
# We will be processing two diff images simultaneously ,
# i.e  2 Images, 3 Channels, 5x5 Size

    batch_size = 2     
    input_image = np.random.randint( 0,10 , (batch_size , 3,5,5) )


# 3 channels same as i/p img(must match) , with 2filters i.e 2 feature maps for each_image
# 2 Filters, 3 Channels each, 3x3 size
    filters = 2
    weights = np.random.randint(0,2 , (filters,3,3,3) )


#  Biases: One number per Filter
    bias = np.random.randint(100,105, (filters))

    print(f"Input_image - {input_image}")

    conv = conv2d()

    feature_maps = conv.forward_pass(input_image , weights ,bias, padding = 1 , stride = 2)
    print(feature_maps.shape)
    print(f"Feature Map1 - {feature_maps[0]}")
    print(f"Feature Map2 - {feature_maps[1]}")    


# for maxpool , the output_matrix is serving as_the inp to it , so_Asto shrink_down the image
    mxpool = maxpool()
    max = mxpool.forward_pass(feature_maps , stride= 2 , pool_size = 2)
    print(max.shape)
    print(f"Maxpooled Feature Map1 - {max[0]}")
    print(f"Maxpooled Feature Map2 - {max[1]}") 


