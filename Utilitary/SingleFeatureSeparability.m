% This function calculates the importance levels of the features = weights between 0 and 1 
% according to the single feature approach in the separability criterion (each feature is checked for its
% discriminatory power separately and independently from the others)
%
% [feature_weight_vector,help_measures,sep_criterion] = SingleFeatureSeparability(feature_matrix,label_vec)
%
%  Input: feature_matrix .... the whole data matrix or the initial data matrix when performing stream mining containing p input features
%         label_vec ......... the label vector corrsponding to the inputs in feature_matrix
%
%  Output: feature_weight_vector ... a vector of size p with p the number of input features containing their (global) importance levels for the current classification problem, the 
%                                    most important feature recieves a weight of 1, the others are relatively normalized within [0,1[ to the most important one. 
%          help_measures ........... important measures needed for calculating the feature weights and important for updating them during online stream mining --- should be 
%                                    internally handled and not provided to a calling software
%          sep_criterion ........... the separability criterion used as basis for calculating the feature weights, only for internal usage
%
% implemented by Edwin L., May 2009

function [feature_weight_vector,help_measures,sep_criterion] = SingleFeatureSeparability(feature_matrix,label_vec)

number_of_classes = max(label_vec)+1;  % we always assume that the label index starts from 0 

[rows,columns_full] = size(feature_matrix);

for I=1:1:columns_full  % for all features in the feature matrix calculate the separability criterion
    
     % first do the calculation of the within class scatter over all classes
     mean_all = mean(feature_matrix(:,I));
     help_measures.mean_all(I) = mean_all;
     withinclass_scatter(I) = 0.0;
     for K=1:1:number_of_classes  % for all classes a separate within class scatter 
         
        samples_actclass = find(label_vec == K-1);
        number_clsamples = length(samples_actclass);
        
        clear feature_vector_actclass;
        feature_vector_actclass = feature_matrix(samples_actclass,I); 
        
        withinclass_scatter(I) = withinclass_scatter(I) + number_clsamples*var(feature_vector_actclass);
        
        help_measures.variance(I,K) = var(feature_vector_actclass);
        help_measures.nr_samples_class(K) = number_clsamples;
     end
        
     betweenclass_scatter(I) = 0.0;
     % second do the calculation of the between class scatter 
     for K=1:1:number_of_classes  % for all classes a separate within class scatter 
         
        samples_actclass = find(label_vec == K-1);
        number_clsamples = length(samples_actclass);
        
        clear feature_vector_actclass;
        feature_vector_actclass = feature_matrix(samples_actclass,I); 
        help_measures.mean_class(I,K) = mean(feature_vector_actclass);
        
        betweenclass_scatter(I) = betweenclass_scatter(I) + ...
             number_clsamples*((mean_all - mean(feature_vector_actclass)))^2;
     end
     
     sep_criterion(I) = betweenclass_scatter(I) / withinclass_scatter(I);
     
end

feature_weight_vector = sep_criterion ./ max(sep_criterion);  % normalization to see how much more the most important feature differs in its importance to the other features

help_measures.nr_samples = rows; 
help_measures.nr_classes = number_of_classes;




