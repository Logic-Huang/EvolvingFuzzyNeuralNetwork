% Function for calculating the similarity degree between two rules based on
% the similarity between two clusters 
%
% implemented by Edwin L., March 2010

function similarity = calculate_rule_similarity(cluster_centers,cluster_sigmas,index1,index2,Max_est,Min_est,method)

[nr_clusters,dimension] = size(cluster_centers);

eps = 0.001;
similar_part =[];
if method == 0 | method == 2  % this is the similarity measure after Edwin and Jean-Luc based on the cutting points in the single dimensions (implemented March 2010 for IEEE SMC-B paper)

    for I=1:1:dimension  % comment Edwin L. (June 2010): maybe here using 'dimension-1' omitting the output variable/feature in the similarity calculation process..??

        %clear inflection_points;
        [inflection_points] = calculate_inflection_Gaussian(cluster_centers(index1,I),cluster_centers(index2,I),max(cluster_sigmas(index1,I),eps),max(cluster_sigmas(index2,I),eps));

        for J=1:1:2
            if ((inflection_points(J,1) >= cluster_centers(index1,I)) & (inflection_points(J,1) <= cluster_centers(index2,I))) | ((inflection_points(J,1) <= cluster_centers(index1,I)) & (inflection_points(J,1) >= cluster_centers(index2,I)))
                similar_part(I) = inflection_points(J,2);
            end
        end

    end

    % now aggregate over all similarity degrees by taking the minimum norm 

    %similarity = min(similar_part);  %originally it was planned to take the
    %minimum, but that is too strict: consider the case where in 19 dimensions
    %the clusters are falling exactly together and in 1 the similarity is
    %slightly below the threshold 

    if(isempty(similar_part))
      similarity=0;% mean should be a more reasonable option, as taking account the dimensionality of the learning problem 
    else
    
     similarity = mean(similar_part);    
    end
        
        
        % (one dim. has less influence in high-dim spaces than in low-dim spaces)

    % third variant with a tolerance band
    % if min(similar_part) >= 0.4 
    %     similarity = mean(similar_part);
    % else
    %     similarity = min(similar_part);
    % end

elseif method == 1    % this is the similarity = overlap degree measure after the inclusion metric by Eyke and Edwin (implemented November 2010 for EUSFLAT 2011 paper)
    
    for I=1:1:dimension
        
        sum_minimum = 0.0;
        sum_B = 0.0;
        sum_A = 0.0;
        
        K=Min_est(I):(Max_est(I)-Min_est(I))/100.:Max_est(I);  % 30 steps should be sufficient for good accuracy and hopefully not too slow during on-line process
                 
        msf_degree1 = evalmf(K,[max(cluster_sigmas(index1,I),eps) cluster_centers(index1,I)],'gaussmf');
        msf_degree2 = evalmf(K,[max(cluster_sigmas(index2,I),eps) cluster_centers(index2,I)],'gaussmf');
        
        msf_matrix = [msf_degree1; msf_degree2];
        
        sum_minimum = sum(min(msf_matrix));
        sum_B = sum(msf_degree2);
        sum_A = sum(msf_degree1);
                          
        
        overlap_degree1(I) = sum_minimum/sum_B;
        overlap_degree2(I) = sum_minimum/sum_A;
        
    end
   
    
    overlap_degree_overall1 = min(overlap_degree1);   % the minimum t-norm for calculating the overall overlap degree (over all dimensions)
    overlap_degree_overall2 = min(overlap_degree2);   % the minimum t-norm for calculating the overall overlap degree (over all dimensions)
    
    similarity = max(overlap_degree_overall1,overlap_degree_overall2);
    
end


