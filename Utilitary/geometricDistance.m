function [ result] = geometricDistance(A,B, n)

[numeroPontos numeroVariaveis] = size(A);

result=0;
for i = 1:numeroPontos
    
    result=result+(A(i,n).centro-B(i,n).centro)^2+(A(i,n).sigma-B(i,n).sigma)^2;
end

end