% This function calculates the importance levels of the features = weights between 0 and 1 
% according to the leave-one out approach in Fisher's separability
% criterion, as proposed in
%
% implemented by Edwin L., May 2009

function [feature_weight_vector,help_measures,fishers_criterion] = LeaveOneOutSeparabilityCertainty(feature_matrix,label_vec,Certainty,reg_flag,norm_var)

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
        feature_matrix_actcer=Certainty(samples_actclass,:);
        cov_matrix_actclass = number_clsamples.*weightedcov(feature_matrix_actclass, feature_matrix_actcer);
        help_measures.cov_matrix(:,:,K,I) = weightedcov(feature_matrix_actclass, feature_matrix_actcer);

        cov_matrix_alltog = cov_matrix_alltog + cov_matrix_actclass;

    end
    
    cov_matrix_alltog;

    % second compute the between-class variance
    %mean_vector  = mean(feature_matrix_oneout); % preciso calcular a media ponderada.
    vectorCertainty=[];
    [lin, col]=size(feature_matrix_oneout);
    for M=1:1:col
      vectorCertainty=[vectorCertainty;Certainty'];  
    end
    % as discussed per email no certainty information when calculating the overall mean => use the standard mean 
    %mean_vector  = sum(vectorCertainty'.*feature_matrix_oneout)./sum(vectorCertainty');
    mean_vector = mean(feature_matrix_oneout);
    
    betscatter_matrix_alltog = zeros(columns);
    for K=1:1:number_of_classes

        samples_actclass = find(label_vec == K-1);

        clear feature_matrix_actclass;
        feature_matrix_actclass = feature_matrix_oneout(samples_actclass,:); 
        feature_matrix_actcer = Certainty(samples_actclass,:);
        %mean_vector_class = mean(feature_matrix_actclass);
         vectorCertainty=[];
        [lin, col]=size(feature_matrix_actclass);
        for M=1:1:col
         vectorCertainty=[vectorCertainty;feature_matrix_actcer'];  
         end
        mean_vector_class = sum(vectorCertainty'.*feature_matrix_actclass)./sum(vectorCertainty');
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
     feature_matrix_actcer=Certainty(samples_actclass,:);

     vectorCertainty=[];
     [lin, col]=size(feature_matrix_actclass);
     for M=1:1:col
         vectorCertainty=[vectorCertainty;feature_matrix_actcer'];
     end
     wmean_vector_class = sum(vectorCertainty'.*feature_matrix_actclass)./sum(vectorCertainty');
     %mean_vector_class = mean(feature_matrix_actclass);
     help_measures.wmean_class(K,:) = wmean_vector_class;
     
     % this is also needed as additional information 
     mean_vector_class = mean(feature_matrix_actclass);
     help_measures.mean_class(K,:) = mean_vector_class;
     
     number_clsamples = length(samples_actclass);
     help_measures.nr_samples_class(K) = number_clsamples;
     
     %mean_vector_cer = mean(feature_matrix_actcer);
     %help_measures.mean_cer_class(K,:) = mean_vector_cer; %save the mean of Certainty for each class
     
     help_measures.mean_all = mean(feature_matrix);
     
     % additional help measures for updating the weighted covariance incrementally needed
     help_measures.wsum(K) = sum(Certainty(samples_actclass,1));  % Paolo, here please take care to have only one certainty value per sample! => column vector of certainty values
     help_measures.wsum_squared(K) = sum(Certainty(samples_actclass,1).^2);
     
end

help_measures.nr_classes = number_of_classes;
help_measures.nr_samples = rows;

    
