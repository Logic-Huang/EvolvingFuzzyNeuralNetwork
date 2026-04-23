function[y] = predict(ahn,x)
    
    [n,centers,omega,~,H,idx] = deploy(ahn);
    y = predict_flat(n,centers,omega,H,idx,x);
    
end