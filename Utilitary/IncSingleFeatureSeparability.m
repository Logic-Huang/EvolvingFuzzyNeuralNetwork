% This function performs the incremental update of the feature weight vector after the 
% scatter separability criterion, which is updated (required update of covariance matrix and update of 
% between class scatter matrix)
%
% [feat_weight_vector,help_measures] = IncSingleFeatureSeparability(feature_matrix,label_vec,help_measures)
%
%  Input: feature_matrix .... containing the p input features of the new samples (in blocks or as singles) from the stream (e.g. all samples in the current active learning buffer)
%         label_vec ......... the label vector corrsponding to the inputs in feature_matrix
%
%  Output: feature_weight_vector ... a vector of size p with p the number of input features containing their (global) importance levels for the current classification problem, the 
%                                    most important feature recieves a weight of 1, the others are relatively normalized within [0,1[ to the most important one. 
%          help_measures ........... important measures needed for calculating the feature weights and important for updating them during online stream mining --- should be 
%                                    internally handled and not provided to a calling software
% implemented by Edwin L., May 2009

function [feat_weight_vector,help_measures] = ...
      IncSingleFeatureSeparability(feature_matrix,label_vec,help_measures)


% first update the covariance matrices over all classes and feature combinations (always left one feature out)

[rows,columns_full] = size(feature_matrix);

for J=1:1:rows % do the update for each sample (often only 1 sample is stored in feature_matrix but could be also more, then
                % we should simulate single-pass sample mode incremental learning) 
    act_class = label_vec(J)+1;
    
    for I=1:1:columns_full
        
        updated_mean = (help_measures.mean_class(I,act_class)*help_measures.nr_samples_class(act_class)+feature_matrix(J,I))/(help_measures.nr_samples_class(act_class)+1);
        
        % update the variance with the recursive variance formula including rank-1 modification 
        help_measures.variance(I,act_class) = (help_measures.nr_samples_class(act_class)*help_measures.variance(I,act_class)+ ...
                         (help_measures.nr_samples_class(act_class)+1)*(updated_mean - help_measures.mean_class(I,act_class))^2+ ...
                         (updated_mean - feature_matrix(J,I))^2)/(help_measures.nr_samples_class(act_class)+1);
                     
        help_measures.mean_class(I,act_class) = updated_mean; 
        
        withinclass_scatter(I) = 0.0;
        for K=1:1:help_measures.nr_classes
            withinclass_scatter(I) = withinclass_scatter(I) + (help_measures.nr_samples_class(K)+1)*help_measures.variance(I,K);
        end
        
        help_measures.mean_all(I) = (help_measures.mean_all(I)*help_measures.nr_samples+feature_matrix(J,I))/(help_measures.nr_samples+1);
        
        betweenclass_scatter(I) = 0.0;
        for K=1:1:help_measures.nr_classes
            betweenclass_scatter(I) = betweenclass_scatter(I) + ...
                (help_measures.nr_samples_class(act_class)+1)*((help_measures.mean_all(I) - help_measures.mean_class(I,K)))^2;
        end
        
        
        sep_criterion(I) = betweenclass_scatter(I) / withinclass_scatter(I);
        
    end

    feat_weight_vector = sep_criterion ./ max(sep_criterion);

    help_measures.nr_samples_class(act_class) = help_measures.nr_samples_class(act_class) + 1;
    help_measures.nr_samples = help_measures.nr_samples + 1;    
    
end
        