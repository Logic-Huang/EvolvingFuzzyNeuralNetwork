% This function calculates the importance levels of the features = weights between 0 and 1 
% according to the leave-one out approach in Fisher's separability
% criterion, as proposed in
%
% implemented by Edwin L., May 2009

function [feature_weight_vector,help_measures,fishers_criterion] = LeaveOneOutSeparabilityUncertainty(feature_matrix,label_vec,reg_flag,norm_var)

number_of_classes = max(label_vec)+1;  % we always assume that the label index starts from 0 

[rows,columns_full] = size(feature_matrix);

THRESH_COND = 1000000000000000; 

for I=1:1:columns_full

    feature_matrix_oneout = feature_matrix;
    feature_matrix_oneout(:,I) = [];   % cut the current feature out and compute the separability criterion

    [rows,columns] = size(feature_matrix_oneout);

    % first compute the within-class variance
    cov_matrix_alltog = zeros(columns);
    for K=1:1:number_of_classes

        samples_actclass = find(label_vec == K-1);
        number_clsamples = length(samples_actclass);

        clear feature_matrix_actclass;
        feature_matrix_actclass = feature_matrix_oneout(samples_actclass,:); 

        cov_matrix_actclass = number_clsamples.*cov(feature_matrix_actclass);
        help_measures.cov_matrix(:,:,K,I) = cov(feature_matrix_actclass);

        cov_matrix_alltog = cov_matrix_alltog + cov_matrix_actclass;

    end
    
    cov_matrix_alltog;

    % second compute the between-class variance
    mean_vector  = mean(feature_matrix_oneout);
    betscatter_matrix_alltog = zeros(columns);
    for K=1:1:number_of_classes

        samples_actclass = find(label_vec == K-1);

        clear feature_matrix_actclass;
        feature_matrix_actclass = feature_matrix_oneout(samples_actclass,:); 

        mean_vector_class = mean(feature_matrix_actclass);

        number_clsamples = length(samples_actclass);

        betscatter_matrix_actclass = number_clsamples.*((mean_vector_class-mean_vector)'*(mean_vector_class-mean_vector));
        help_measures.betscatter_matrix(:,:,K,I) =  betscatter_matrix_actclass;
        
        betscatter_matrix_alltog = betscatter_matrix_alltog + betscatter_matrix_actclass;

    end
    %cond(betscatter_matrix_alltog)
    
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
    
    %fishers_criterion(I) = trace(inv(cov_matrix_alltog+alpha_final.*eye(columns))*betscatter_matrix_alltog);
    fishers_criterion(I) = trace(betscatter_matrix_alltog)/trace((cov_matrix_alltog+alpha_final.*eye(columns)));
    %abs(det(betscatter_matrix_alltog+0.1.*eye(columns)))/abs(det(cov_matrix_alltog));
    %fishers_criterion(I) = abs(trace(betscatter_matrix_alltog))/abs(det(cov_matrix_alltog))
    
end

if norm_var == 0 % (default case)
    feature_weight_vector = 1 - (fishers_criterion - min(fishers_criterion))/max(fishers_criterion);
else  % normalize all to [0,1] 
    feature_weight_vector = 1 - ((fishers_criterion - min(fishers_criterion))/(max(fishers_criterion)-min(fishers_criterion)));
end
    
% also return the help measures needed for evaluating the criterion as these may be further adapted within 
% incremental on-line mode, some of these are already assigned in the code above
for K=1:1:number_of_classes
    
     samples_actclass = find(label_vec == K-1);

     clear feature_matrix_actclass;
     feature_matrix_actclass = feature_matrix(samples_actclass,:); 

     mean_vector_class = mean(feature_matrix_actclass);
     help_measures.mean_class(K,:) = mean_vector_class;
     
     number_clsamples = length(samples_actclass);
     help_measures.nr_samples_class(K) = number_clsamples;
     
     help_measures.mean_all = mean(feature_matrix);
     
end

help_measures.nr_classes = number_of_classes;
help_measures.nr_samples = rows;

    
