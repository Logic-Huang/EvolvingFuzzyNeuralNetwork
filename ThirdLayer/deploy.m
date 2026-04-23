function[n,centers,omega,B,H,H_idx] = deploy(ahn)
    
    [nLin, nCol] = size(ahn.H);
    n       = ahn.n;
    centers = ahn.Pi;
    omega   = ahn.C.Omega;
    B       = ahn.C.B;
    H       =[];
    
    for i = 1:nCol
        H          = [H;ahn.H(i).H];
        H_idx(i,:) = size(ahn.H(i).H);
    end
    
end