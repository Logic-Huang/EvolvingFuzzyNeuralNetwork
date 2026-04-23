% This functions performs the incremental update of the feature weight vector after the 
% scatter separability criterion, which is updated (required update of covariance matrix and update of 
% between class scatter matrix)
%
% Reg_flag denotes whether regularization in feature weighting (when inverting the covariance matrix) should be 
% performed or not
%
% implemented by Edwin L., May 2009
% extended in May 2021 for a weighted version of Dy-Brodley separability criterion
% an addition parameter is 'certainty_values' which contain the certainty level for each new incoming sample (stored in feature_matrix)

function [feat_weight_vector,help_measures] = ...
      IncLeaveOneOutSeparabilityCertaintly(feature_matrix,label_vec,help_measures,certainty_values,reg_flag,norm_var)

  
THRESH_COND = 1000000000000000; 

% first update the covariance matrices over all classes and feature combinations (always left one feature out)

[rows,columns_full] = size(feature_matrix);

for J=1:1:rows % do the update for each sample (often only 1 sample is stored in feature_matrix but could be also more, then
                % we should simulate single-pass sample mode incremental learning) 
                act_class = label_vec(J)+1;  % here it is assumed that the class labels always start from 0 (and not from 1) ! 
          
    % save the old information help_measures_old, as below the old weighted means are needed 
    help_measures_old = help_measures;  
                
    % update the mean over the class the current sample falls 
    help_measures.mean_class(act_class,:) = (help_measures.nr_samples_class(act_class).*help_measures.mean_class(act_class,:)+feature_matrix(J,:))/(help_measures.nr_samples_class(act_class)+1);
   
    % update the weighted mean over the class the current sample falls 
    % first update the sum of the certainty weights for the current class
    help_measures.wsum(act_class) = help_measures.wsum(act_class) + certainty_values(J); 
    % then update the sum of the squared certainty weights for the current class
    help_measures.wsum_squared(act_class) = help_measures.wsum_squared(act_class) + certainty_values(J)^2;
    % after the phython code, update the weighted mean of all features (for the current class)
    help_measures.wmean_class(act_class,:) = help_measures.wmean_class(act_class,:) + (certainty_values(J) ./ help_measures.wsum(act_class)) .* (feature_matrix(J,:) - help_measures.wmean_class(act_class,:));
        
    for I=1:1:columns_full
        
        feature_matrix_oneout = feature_matrix;
        feature_matrix_oneout(:,I) = [];   % cut the current feature out and compute the separability criterion

        [rows,columns] = size(feature_matrix_oneout);

        % first update the covariance matrix of the class to which the
        % current sample belongs (Sb)
        % after formula from Phython code
        % here we have to use the old (not updated) weighted mean vector and the new (updated) one according to the Phython code 
        wmean_class_vector = help_measures.wmean_class(act_class,:);
        wmean_class_vector_old = help_measures_old.wmean_class(act_class,:);
        wmean_class_vector(I) = [];
        wmean_class_vector_old(I) = [];
        
        help_measures.cov_matrix(:,:,act_class,I) = help_measures.cov_matrix(:,:,act_class,I) .* help_measures.wsum(act_class) + certainty_values(J) * ((feature_matrix_oneout(J,:) - wmean_class_vector_old)' * (feature_matrix_oneout(J,:) - wmean_class_vector));
        help_measures.cov_matrix(:,:,act_class,I) = help_measures.cov_matrix(:,:,act_class,I) ./ help_measures.wsum(act_class);
 
        cov_matrix_alltog = zeros(columns);
        for K=1:1:help_measures.nr_classes
            % the intensity of the contribution of one covariance matrix per class now depends on the sum of the weights of this class (which is the sum of the certainty levels)
            cov_matrix_alltog = cov_matrix_alltog + (help_measures.wsum(K)).*help_measures.cov_matrix(:,:,K,I);
        end
        cov_matrix_alltog;

        % second update the between class scatter matrix (Sw)
        % here we need the already updated mean_vector which is now already stored in wmean_class ;-}
        wmean_class_vector = help_measures.wmean_class(act_class,:); %(help_measures.nr_samples_class(act_class).*help_measures.mean_class(act_class,:)+feature_matrix(J,:))/(help_measures.nr_samples_class(act_class)+1);
        wmean_class_vector(I) = [];
        % this stays because it is the mean over all classes (no certainty entries needed according to Edwin's <-> Paolo's email agree)
        mean_vector = (help_measures.nr_samples.*help_measures.mean_all+feature_matrix(J,:))/(help_measures.nr_samples+1);
        mean_vector(I) = [];
        
        % here changed to wmean for the class vectors and wsum as multiplicator
        help_measures.betscatter_matrix(:,:,act_class,I) = (help_measures.wsum(act_class)).*((wmean_class_vector-mean_vector)'*(wmean_class_vector-mean_vector));

        betscatter_matrix_alltog = zeros(columns);
        for K=1:1:help_measures.nr_classes
            betscatter_matrix_alltog = betscatter_matrix_alltog + help_measures.betscatter_matrix(:,:,K,I);
        end
        
        if reg_flag == 1
        
             if cond(cov_matrix_alltog) > THRESH_COND % if the condition is really bad, then regularize hesse matrix with + alpha*I 
                                              % (classical regularization)

                 eigenvalues = eig(cov_matrix_alltog);
                 eigenvalues_max = max(eigenvalues);
                 eigenvalues_min = min(eigenvalues);

                 alpha_final = (2*eigenvalues_max)/THRESH_COND; 

             else
                alpha_final = 0;
             end
         
        else
            alpha_final = 0;
        end
        
        fishers_criterion(I) = trace(inv(cov_matrix_alltog+alpha_final.*eye(columns))*betscatter_matrix_alltog);

    end
    
    
    % update the mean over the class the current sample falls in and update the mean over all samples --- this should stay as needed above (mean_all)
    % help_measures.mean_class(act_class,:) = (help_measures.nr_samples_class(act_class).*help_measures.mean_class(act_class,:)+feature_matrix(J,:))/(help_measures.nr_samples_class(act_class)+1);
    help_measures.mean_all = (help_measures.nr_samples.*help_measures.mean_all+feature_matrix(J,:))/(help_measures.nr_samples+1);
    
    
    % update the number of samples seen so far and the number of samples seen so far for that class the current samples belongs to --- this can stay as well to have the sample count (without certainty) in the help_measures as additional information: does not harm, cos very fast to calculate
    help_measures.nr_samples = help_measures.nr_samples + 1;
    help_measures.nr_samples_class(act_class) = help_measures.nr_samples_class(act_class) + 1;
    
    % update the feature weight vector which is the final output
    if norm_var == 0
        feat_weight_vector = 1 - (fishers_criterion - min(fishers_criterion))/max(fishers_criterion);
    else
        feat_weight_vector = 1 - ((fishers_criterion - min(fishers_criterion))/(max(fishers_criterion)-min(fishers_criterion)));
    end
    
end
