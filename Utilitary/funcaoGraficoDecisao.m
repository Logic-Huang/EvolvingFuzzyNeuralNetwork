function[mid]= funcaoGraficoDecisao(X,Y,colors)
dt = DelaunayTri(X);
[nLin, nCol] = size(X);
m = 2;
triplot(dt);

idx= 1;
for i=1:2*nLin
    connections{i}.edges = [];
end

[nLinT, nColT] = size(dt.Triangulation);
for i=1:nColT
    p = dt.Triangulation(i,:);
    edges(idx,:) = [p(1) p(2)];
    edges(idx+1,:) = [p(1) p(3)];
    edges(idx+2,:) = [p(2) p(3)];
    connections{p(1)}.edges = [connections{p(1)}.edges p(2) p(3)];
    connections{p(2)}.edges = [connections{p(2)}.edges p(1) p(3)];
    connections{p(3)}.edges = [connections{p(3)}.edges p(1) p(2)];
    idx = idx + 3;
end
idx= 1;
for i=1:2*nLin
    connections{i}.edges = unique(connections{i}.edges);
end

 
idx =1;
for i=1:size(edges)
    p1 = edges(i,1);
    p2 = edges(i,2);
    
    for k=1:m
        mid(k) = (X(p1,k)+X(p2,k))/2;
    end
 r = pdist2(X(p1,:), mid);
    is_valid_edge = 1;
    neigh = unique ([connections{p1}.edges connections{p2}.edges]);
   
    for j=1:length(neigh)
        k = neigh(j);
        if (k ~= p1 && k ~= p2)
            d = pdist2(mid, X(k,:));
            if (d <= r)
                is_valid_edge = 0;
                break;
            end
        end
    end
    if (is_valid_edge==1)
        gedges(idx,:) = [p1 p2];
        idx = idx + 1;
    end
end
    figure
 hold on;
 for i=1:length(X)
 	plot(X(i,1),X(i,2),colors{Y(i)+2},'MarkerSize', 15);
 end
 for i=1:size(mid,1)
     plot(mid(i,1),mid(i,2),'ks','MarkerSize', 10);
 end 