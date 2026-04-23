function [q_idx] = validateSamples(x, y, x_u, qn)

    loc = mean(x);
    sdev = std(x);
    x = (x - loc)./(sdev);
    x_u = (x_u - loc)./(sdev);
    % TRAIN parameters classification model
    [theta] = BCMG_train(x, y);
    % PREDICT UNLABELLED DATA
    [~, py_xD, ~, ~, px_D] = BCMG_predict(x_u, theta);
    % DEFINE UNCERTAIN POINTS
    [q_idx] = uncertain_sample(py_xD, px_D, x_u, size(x_u,1), qn);

end