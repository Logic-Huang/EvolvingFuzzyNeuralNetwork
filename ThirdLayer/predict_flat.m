function[y] = predict_flat(n,centers,omega,H,idx,x)
    
    [samples,dim] = size(x);
    dim_out = size(H,2);
    y       = zeros(samples,dim_out);
    ending = cumsum(idx(:,1))';
    start  = [1,1+cumsum(idx(1:(end-1),1))'];
    
    for i = 1:samples
        
        % Determine which molecule will fire up
        [~,molecule] = min(sqrt(sum((repmat(x(i,:),n,1) - centers).^2,2)));
        
        if isempty(molecule)
            molecule = 1;
        end
        
        % Evaluate over the CH-molecule
        weights = H(start(molecule):ending(molecule),:);
        num_weights = omega(molecule)+1;
        window = 1:num_weights;
        
        for o = 1:dim_out
            for j = 1:dim
                shift = window + num_weights*(j-1);
                y(i,o) = y(i,o) + polyval(flip(weights(shift,o)),x(i,j));
            end
        end
    
    end
       
end