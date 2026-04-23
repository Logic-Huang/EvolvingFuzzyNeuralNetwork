% function for calculating the inflection points of two Gaussian fuzzy sets
% specified by their centers and widths
%
% implemented by Edwin L., March 2010,  for Journal paper FLEXFIS++ and
% on-line complexity reduction techniques for eliminating redundancies
%
% needed for calculating the similarity of clusters 
%
% center1 .... center of first Gaussian fuzzy set
% center2 .... center of second Gaussian fuzzy set
% sigma1 ..... width of first Gaussian fuzzy set
% sigma2 ..... width of second Gaussian fuzzy set
%
% Return value: inflection_points - a matrix containing the two inflection
% points: if only one exist (as centers coincide), then this is stated twice in the matrix  

function [inflection_points] = calculate_inflection_Gaussian(center1,center2,sigma1,sigma2)

% if length(sigma1) > 1
%     sigma1(2:end) = [];
% end
% if length(sigma2) > 1
%     sigma2(2:end) = [];
% end
% 
% if length(center1) > 1
%     center1(2:end) = [];
% end
% if length(center2) > 1
%     center2(2:end) = [];
% end

if length(center1) > 1
    center1 = center1(1);
    sigma1 = sigma1(1);
end
if length(center2) > 1
    center2 = center2(1);
    sigma2 = sigma2(1);
end


if sigma1 == sigma2
   inflection_points(1,1) = (center1+center2)./2.0;
   inflection_points(2,1) = (center1+center2)./2.0;
else
    inflection_points(1,1) = -((center2*sigma1^2-center1*sigma2^2)./(sigma2^2-sigma1^2)) + sqrt(((center2*sigma1^2-center1*sigma2^2)./(sigma2^2-sigma1^2))^2-(center1^2*sigma2^2-center2^2*sigma1^2)/(sigma2^2-sigma1^2));

    inflection_points(2,1) = -((center2*sigma1^2-center1*sigma2^2)./(sigma2^2-sigma1^2)) - sqrt(((center2*sigma1^2-center1*sigma2^2)./(sigma2^2-sigma1^2))^2-(center1^2*sigma2^2-center2^2*sigma1^2)/(sigma2^2-sigma1^2));
end
    
inflection_points(1,2) = exp(-0.5*((inflection_points(1,1)-center1)^2./(sigma1^2)));

inflection_points(2,2) = exp(-0.5*((inflection_points(2,1)-center2)^2./(sigma2^2)));

