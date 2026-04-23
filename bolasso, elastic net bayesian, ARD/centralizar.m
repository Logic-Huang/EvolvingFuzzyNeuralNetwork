function [newz, newy]= centralizar (z,y)
% center input and output, so we can estimate w0 separately
xbar = mean(z);
newz = z - repmat(xbar,size(z,1),1);
ybar = mean(y); 
newy = y-ybar; 
end