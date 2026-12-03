classdef complexLSTM < nnet.layer.Layer & nnet.layer.Formattable & nnet.layer.Acceleratable
    % complexLSTM (real-input, real-domain simulation of complex LSTM)
    % Assumes input EEG is purely real (x_imag = 0).
    % Imaginary dynamics are learned via W2 (input) and Q (recurrent).
    %
    % Parameters (all real):
    %   W1 : W_r (input->hidden, real)      [4H x C]
    %   W2 : W_i (input->hidden, imag)      [4H x C]
    %   U  : U_r (hidden->hidden, real)     [4H x H]
    %   Q  : U_i (hidden->hidden, imag)     [4H x H]
    %   b1 : b_r (real bias)                [4H x 1]
    %   b2 : b_i (imag bias)                [4H x 1]
    %
    % State/outputs are stacked as [real; imag] along channels (size 2H).

    properties
        NumHiddenUnits
        OutputMode % "sequence" (default) or "last"
    end

    properties (Learnable)
        W1 % W_r
        W2 % W_i
        U  % U_r
        Q  % U_i
        b1 % b_r
        b2 % b_i
    end

    properties (State)
        memoryReal       % [H, B]
        memoryImaginary  % [H, B]
        hiddenReal       % [H, B]
        hiddenImag       % [H, B]
    end

    methods
        function layer = complexLSTM(numHiddenUnits, args)
            arguments
                numHiddenUnits (1,1) {mustBeInteger,mustBePositive}
                args.Name (1,1) string = ""
                args.OutputMode (1,1) string = "sequence"
            end
            layer.NumHiddenUnits = numHiddenUnits;
            layer.Name = args.Name;
            layer.OutputMode = args.OutputMode;
            layer.Description = "Real-input complex LSTM (Cartesian) with " + numHiddenUnits + " hidden units";
        end

        function layer = initialize(layer, layout)
            % Determine input channels C (real EEG only)
            idxC = finddim(layout,"C");
            numInputChannelsReal = layout.Size(idxC);
            H = layer.NumHiddenUnits;

            % ---- Learnable parameters ----
            if isempty(layer.W1), layer.W1 = initializeGlorot([4*H, numInputChannelsReal]); end  % W_r
            if isempty(layer.W2), layer.W2 = initializeGlorot([4*H, numInputChannelsReal]); end  % W_i
            if isempty(layer.U),  layer.U  = initializeOrthogonal([4*H, H]); end                 % U_r
            if isempty(layer.Q),  layer.Q  = initializeOrthogonal([4*H, H]); end                 % U_i

            % Biases: real bias with unit-forget init; imaginary bias zero
            if isempty(layer.b1)
                layer.b1 = initializeUnitForgetGate(4, H);         % helps f-gate start > 0
            end
            if isempty(layer.b2)
                layer.b2 = zeros(4*H,1,'like',layer.W1);           % avoid arbitrary initial rotation
            end

            % ---- States ----
            if isempty(layer.memoryReal),      layer.memoryReal      = zeros(H,1,'like',layer.W1); end
            if isempty(layer.memoryImaginary), layer.memoryImaginary = zeros(H,1,'like',layer.W1); end
            if isempty(layer.hiddenReal),      layer.hiddenReal      = zeros(H,1,'like',layer.W1); end
            if isempty(layer.hiddenImag),      layer.hiddenImag      = zeros(H,1,'like',layer.W1); end

            if canUseGPU, layer = layer.initializeGPUlayer(); end
        end

        function [Y,hiddenReal,hiddenImag, memoryReal,memoryImaginary] = predict(layer, X)
            % X: [C,B,T] real EEG only (dlarray or numeric)
            % Y: [2H,B,T] stacked [h_real; h_imag] when OutputMode=="sequence"
            %    or [2H,B,1] when OutputMode=="last"

            % Ensure labeled dims, then strip for explicit sizing
            X = dlarray(X,'CBT');
            X = stripdims(X);

            H = layer.NumHiddenUnits;
            C = size(X,1);
            B = size(X,2);
            T = size(X,3);

            % --- Input affine terms (x_imag = 0) ---
            % Zr_in = W_r * x_r + b_r
            % Zi_in = W_i * x_r + b_i
            preactRealInput = pagemtimes(layer.W1, X) + layer.b1; % [4H,B,T]
            preactImagInput = pagemtimes(layer.W2, X) + layer.b2; % [4H,B,T]

            % Allocate output
            if layer.OutputMode == "sequence"
                Y = zeros(H, B, T, 'like', X);
            else
                Y = zeros(H, B, 1, 'like', X);
            end

            % Initialize per-batch states
            memoryReal      = zeros(H, B, 'like', X);
            memoryImaginary = zeros(H, B, 'like', X);
            hiddenReal      = zeros(H, B, 'like', X);
            hiddenImag      = zeros(H, B, 'like', X);

            % Gate index ranges
            idxForget    = 1:H;
            idxInput     = H+1:2*H;
            idxCandidate = 2*H+1:3*H;
            idxOutput    = 3*H+1:4*H;

            % ---- Time loop ----
            for t = 1:T
                % Recurrent contribution via complex block rules:
                % Zr = Zr_in + (U_r h_r - U_i h_i)
                % Zi = Zi_in + (U_i h_r + U_r h_i)
                U_times_hr = layer.U * hiddenReal;   % [4H,B]
                Q_times_hi = layer.Q * hiddenImag;   % [4H,B]
                Q_times_hr = layer.Q * hiddenReal;   % [4H,B]
                U_times_hi = layer.U * hiddenImag;   % [4H,B]

                preactReal_t = preactRealInput(:,:,t) + (U_times_hr - Q_times_hi);
                preactImag_t = preactImagInput(:,:,t) + (Q_times_hr + U_times_hi);

                % Gates: real & bounded; candidate: component-wise tanh
                forgetGate = sigmoid(preactReal_t(idxForget,:)); % f in (0,1)
                inputGate  = sigmoid(preactReal_t(idxInput ,:)); % i in (0,1)
                outputGate = sigmoid(preactReal_t(idxOutput,:)); % o in (0,1)

                candidateReal = tanh(preactReal_t(idxCandidate,:));
                candidateImag = tanh(preactImag_t(idxCandidate,:));

                % Memory update in R^2: m <- f ⊙ m + i ⊙ c
                memoryReal      = forgetGate .* memoryReal      + inputGate .* candidateReal;
                memoryImaginary = forgetGate .* memoryImaginary + inputGate .* candidateImag;

                % Hidden state: h = o ⊙ tanh(m)
                hiddenReal = outputGate .* tanh(memoryReal);
                hiddenImag = outputGate .* tanh(memoryImaginary);
                
                magOut = sqrt(hiddenReal.^2+hiddenImag.^2);
                if layer.OutputMode == "sequence"
                    Y(:,:,t) = cat(1, magOut); % [2H,B]
                    % Y(:,:,t) = cat(1, hiddenReal); % [2H,B]
                end
            end

            if layer.OutputMode ~= "sequence"
                % Y(:,:,1) = cat(1, hiddenReal);
                Y(:,:,1) = cat(1, magOut);
            end

            Y = dlarray(Y,'CBT');
        end

        function [Y,hiddenReal,hiddenImag, memoryReal,memoryImaginary] = forward(layer, X)
            % For dlnetwork workflows
            [Y,hiddenReal,hiddenImag, memoryReal,memoryImaginary] = predict(layer, X);
        end

        function layer = resetState(layer)
            % Reset persistent states (optional use)
            if nargin < 2, miniBatchSize = 1; end
            H = layer.NumHiddenUnits;
            likeArg = {}; if ~isempty(layer.W1), likeArg = {'like', layer.W1}; end
            layer.memoryReal      = zeros(H, miniBatchSize, likeArg{:});
            layer.memoryImaginary = zeros(H, miniBatchSize, likeArg{:});
            layer.hiddenReal      = zeros(H, miniBatchSize, likeArg{:});
            layer.hiddenImag      = zeros(H, miniBatchSize, likeArg{:});
        end

        function layer = initializeGPUlayer(layer)
            % Move learnables & states to GPU (if not already)
            if ~isa(layer.W1,'gpuArray'), layer.W1 = gpuArray(layer.W1); end
            if ~isa(layer.W2,'gpuArray'), layer.W2 = gpuArray(layer.W2); end
            if ~isa(layer.U ,'gpuArray'), layer.U  = gpuArray(layer.U ); end
            if ~isa(layer.Q ,'gpuArray'), layer.Q  = gpuArray(layer.Q ); end
            if ~isa(layer.b1,'gpuArray'), layer.b1 = gpuArray(layer.b1); end
            if ~isa(layer.b2,'gpuArray'), layer.b2 = gpuArray(layer.b2); end

            if ~isempty(layer.memoryReal)      && ~isa(layer.memoryReal,'gpuArray'),      layer.memoryReal      = gpuArray(layer.memoryReal); end
            if ~isempty(layer.memoryImaginary) && ~isa(layer.memoryImaginary,'gpuArray'), layer.memoryImaginary = gpuArray(layer.memoryImaginary); end
            if ~isempty(layer.hiddenReal)      && ~isa(layer.hiddenReal,'gpuArray'),      layer.hiddenReal      = gpuArray(layer.hiddenReal); end
            if ~isempty(layer.hiddenImag)      && ~isa(layer.hiddenImag,'gpuArray'),      layer.hiddenImag      = gpuArray(layer.hiddenImag); end
        end
    end
end
