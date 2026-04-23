% Training algorithm for original AHN optimization. 
% Hiram Ponce, 29-Jan-2019 V1.1

function[ahn,minOverallError] = train(x,y,n,eta)
    
    % x   - (q x numDims) matrix of inputs, where q is the number of 
    % samples and numDims is the number of dimensions of the sample 
    % data-point.
    % y   - (q x numOuts) matrix of outputs, where q is the number of 
    % samples and numOuts is the number of dimensions of the target 
    % data-point.
    % n   - number of molecules in the hydrocarbon compound.
    % eta - learning rate for centers.
    
    % ahn - structure of the hydrocarbon compound.
    % minOverallError - overall error in the training.
            
    % Initial settings
    MAX_ITER  = 10000;
    TOLERANCE = 1e-6;
    MAX_RI    = 10; 
    
    % Sort data in the outputs
    [y,sortInd] = sort(y);
    x = x(sortInd,:);
    
    % Calculate some useful values
    numOuts = size(y,2); 
    
    % Initialize variables
    error(1:2,1)    = Inf;
    minOverallError = Inf;
    
    % Create a prototype structure of the hydrocarbon compound
    C       = CreateLinearCompound(n);
    H       = struct('H',[]);
    centers = InitialPosition(x,n);
    ahn     = struct('H',H,'Pi',centers,'n',n,'C',C);
    
    iter           = 1;
    tolerance_flag = 0;
    
    % Main loop
    while (iter < MAX_ITER) && ~tolerance_flag
        
        requireRelocation = true;
        relocationIter    = 1;
        
        while requireRelocation && (relocationIter <= MAX_RI)
            
            % Split training data over the molecules
            SigmaSplit   = DataInMolecules(x,y,centers);

            % Initialize procedure for fitting molecular parameters
            errorMolecule = zeros(n+1,numOuts);
            omega = C.Omega;

            % Find molecular parameters
            for i = 1:n
                Xi = SigmaSplit(i).X;
                Yi = SigmaSplit(i).Y;

                if ~isempty(Xi)
                    [H(i).H,errorMolecule(i,:)] = ComputeMoleculeParameters(Xi,Yi,omega(i));
                end
            end
            
            % Relocate empty molecules
            [centers,requireRelocation] = RelocateMolecules(SigmaSplit,centers,errorMolecule);
            relocationIter = relocationIter + 1;
   
        end
        
        if relocationIter >= MAX_ITER
            H       = ahn.H;
            centers = ahn.Pi;
        end
                
        % Update AHN-structure
        error(iter) = sum(sum(errorMolecule,1),2);
        
        if error(iter) < minOverallError
            ahn = struct('H',H,'Pi',centers,'n',n,'C',C);
            minOverallError = error(iter);
        end
      
        % Update centers
        for i = 1:n
            deltaPosMolecule(1,:) = (- eta * (sum(errorMolecule(i,:)) - sum(errorMolecule(i+1,:)))) * ones(1,size(centers,2));
            centers(i,:) = centers(i,:) + deltaPosMolecule;
        end
        
        % Evaluate a stop criterion on tolerance
        if iter > 1
            tolerance_flag = abs(error(iter) - error(iter-1)) <= TOLERANCE;
        end
                
        iter = iter + 1;
        
    end

end

function[C] = CreateLinearCompound(n)

    % Create structure of hydrocarbon compound
    Omega = 3 * ones(n,1);
    Omega(2:(end-1)) = 2;
    B = ones(n-1,1);
    C = struct('Omega',Omega','B',B);

end

function[SigmaSplit] = DataInMolecules(x,y,centers)
    
    % Compute important data
    q = size(x,1);
    n = size(centers,1);
    
    % Initialize splitting structure and distance matrix
    SigmaSplit = struct('X',[;],'Y',[;]);
    dist = zeros(q,n);
    
    % Compute distance matrix
    for i = 1:n
        SigmaSplit(i).X = [];
        SigmaSplit(i).Y = [];
        for j = 1:q
            dist(j,i) = sqrt(sum((x(j,:)-centers(i,:)).^2));
        end
    end
    
    [~,moleculeNumber] = min(dist,[],2); 
    
    % Split data
    for j = 1:q
        SigmaSplit(moleculeNumber(j)).X(end+1,:) = x(j,:);
        SigmaSplit(moleculeNumber(j)).Y(end+1,:) = y(j,:);
    end

end

function[H,error] = ComputeMoleculeParameters(Xi,Yi,Omegai)

    % Suppress warnings from LSE
    warning off all;
    
    % Calculate phi-values in the series of the molecular function
    Phi = CH_X(Xi,Omegai);
    
    % Find the molecular parameters using least-squared error (LSE)
    H = Phi \ Yi;  
    
    % Determine the error (geometric) between the targets and estimates
    error = sqrt(mean(abs(Phi * H - Yi).^2));

end

function[Phi] = CH_X(X,h)

    % Calculate important data
    q       = size(X,1);
    numDims = size(X,2);
    
    % Calculate phi-values in the seires of the molecular function
    Phi = [];
    for i=1:numDims
        varphi = ones(q,1);
        for k=1:h
            varphi = [varphi X(:,i).^k];
        end
        Phi = [Phi varphi]; 
    end

end

function[posMolecules] = InitialPosition(X,n)

    % Initialize centers randoomly inside the input space
    minValue = min(X);
    maxValue = max(X);
    ranges = maxValue - minValue;
    
    posMolecules = ranges(ones(n,1),:).*(rand(n,numel(ranges))) + minValue(ones(n,1),:);

end

function[posMolecules,requireRelocation] = RelocateMolecules(SigmaSplit,posMolecules,errorMolecule)

    n = size(posMolecules,1);
    
    nonEmptyMolecule = zeros(n,1);
    
    for i = 1:n
        nonEmptyMolecule(i,1) = ~isempty(SigmaSplit(i).X);
    end
    
    errorMolecules = errorMolecule(logical(nonEmptyMolecule),:);
    [~, moleculeNumber] = sort(sum(errorMolecules,2),'descend');
    
    seekMolecule = 1;
    
    for i = 1:n
        if ~nonEmptyMolecule(i,1)
            actualMolecule = seekMolecule;
            if numel(moleculeNumber) <= (seekMolecule + 1)
                nextMolecule = 1;
            else
                nextMolecule = seekMolecule + 1;
            end
            radius = 1;
            posMolecules(i,:) = (radius(ones(size(posMolecules,2),1),:)').*(rand(1,size(posMolecules,2))) + posMolecules(moleculeNumber(seekMolecule),:);
            seekMolecule = seekMolecule + 1;
            if seekMolecule > numel(moleculeNumber)
                seekMolecule = 1;
            end
        end
    end
    
    requireRelocation = ~(size(errorMolecules,1) == n);

end
