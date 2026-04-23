function [ result] = absoluteValue(A,B, n)

[numeroPontos numeroVariaveis] = size(A);

result=0;
for i = 1:numeroPontos
    
    result=result+(A(i,n).centro-B(i,n).centro);
end

result=abs(result);
end