% This functions performs the incremental update of the feature weight vector after the 
% scatter separability criterion, which is updated (required update of covariance matrix and update of 
% between class scatter matrix)
%
% Reg_flag denotes whether regularization in feature weighting (when inverting the covariance matrix) should be 
% performed or not
%
% implemented by Edwin L., May 2009

function [feat_weight_vector,help_measures] = ...
      IncLeaveOneOutSeparability(feature_matrix,label_vec,help_measures,reg_flag,norm_var)

  
THRESH_COND = 1000000000000000; 

% first update the covariance matrices over all classes and feature combinations (always left one feature out)

[rows,columns_full] = size(feature_matrix);

for J=1:1:rows % do the update for each sample (often only 1 sample is stored in feature_matrix but could be also more, then
                % we should simulate single-pass sample mode incremental learning) 
    act_class = label_vec(J)+1;
    for I=1:1:columns_full
        
        feature_matrix_oneout = feature_matrix;
        feature_matrix_oneout(:,I) = [];   % cut the current feature out and compute the separability criterion

        [rows,columns] = size(feature_matrix_oneout);

        % first update the covariance matrix of the class to which the current sample belongs
        % after formula 2.7 from book 'Evolving Fuzzy Systems: Methodologies and Applications'
        % here we have to use the old (not updated) mean vector
        mean_class_vector = help_measures.mean_class(act_class,:);
        mean_class_vector(I) = [];
        help_measures.cov_matrix(:,:,act_class,I) = (help_measures.nr_samples_class(act_class).*help_measures.cov_matrix(:,:,act_class,I) + ...
                                      (help_measures.nr_samples_class(act_class)/(help_measures.nr_samples_class(act_class)+1)).* ...
                                      (mean_class_vector-feature_matrix_oneout(J,:))'*(mean_class_vector-feature_matrix_oneout(J,:))) ...
                                      ./(help_measures.nr_samples_class(act_class)+1);
    
        cov_matrix_alltog = zeros(columns);
        for K=1:1:help_measures.nr_classes
            cov_matrix_alltog = cov_matrix_alltog + (help_measures.nr_samples_class(K)+1).*help_measures.cov_matrix(:,:,K,I);
        end
        cov_matrix_alltog;

        % second update the between class scatter matrix 
        % here we need the already updated mean_vector
        mean_class_vector = (help_measures.nr_samples_class(act_class).*help_measures.mean_class(act_class,:)+feature_matrix(J,:))/(help_measures.nr_samples_class(act_class)+1);
        mean_class_vector(I) = [];
        mean_vector = (help_measures.nr_samples.*help_measures.mean_all+feature_matrix(J,:))/(help_measures.nr_samples+1);
        mean_vector(I) = [];
        
        help_measures.betscatter_matrix(:,:,act_class,I) = (help_measures.nr_samples_class(act_class)+1).*((mean_class_vector-mean_vector)'*(mean_class_vector-mean_vector));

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
    
    
    % update the mean over the class the current sample falls in and update the mean over all samples 
    help_measures.mean_class(act_class,:) = (help_measures.nr_samples_class(act_class).*help_measures.mean_class(act_class,:)+feature_matrix(J,:))/(help_measures.nr_samples_class(act_class)+1);
    help_measures.mean_all = (help_measures.nr_samples.*help_measures.mean_all+feature_matrix(J,:))/(help_measures.nr_samples+1);
    
    % update the number of samples seen so far and the number of samples seen so far for that class the current samples belongs to
    help_measures.nr_samples = help_measures.nr_samples + 1;
    help_measures.nr_samples_class(act_class) = help_measures.nr_samples_class(act_class) + 1;
    
    % update the feature weight vector which is the final output
    if norm_var == 0
        feat_weight_vector = 1 - (fishers_criterion - min(fishers_criterion))/max(fishers_criterion);
    else
        feat_weight_vector = 1 - ((fishers_criterion - min(fishers_criterion))/(max(fishers_criterion)-min(fishers_criterion)));
    end
    
end
