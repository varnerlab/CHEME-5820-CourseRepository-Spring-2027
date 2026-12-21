# The functions of the L1a demo. The first one, attend(...), is the one line of linear algebra that the
# demo is about. The other functions prepare images, repeat attend(...), and show the results.

"""
    attend(X, Y, s, β) -> Vector
    attend(X, s, β) -> Vector

Compare the vector `s` with every column of `X`, and return the weighted average of the columns of `Y`.
The softmax function turns the comparisons into weights that are positive and add up to one, and the
columns of `X` most similar to `s` get the largest weights. With three arguments, the function averages
the columns of `X` itself.

### Arguments
- `X`: the stored examples that we compare with `s`, one example per column.
- `Y`: the vectors that we average, one per column of `X`.
- `s`: the vector that we ask about, as long as one column of `X`.
- `β`: how much the closest examples count. At `β = 0`, every example counts equally.

### Returns
- `Vector`: the weighted average, as long as one column of `Y`.
"""
attend(X, Y, s, β) = Y * softmax(β * (X' * s))
attend(X, s, β) = attend(X, X, s, β)

"""
    image_to_vector(image) -> Vector{Float32}

Turn a 28 × 28 image into a vector of 784 gray levels, read row by row. The function subtracts the mean
gray level and divides by the length of the vector, so that every image counts equally in a comparison.

### Arguments
- `image`: a 28 × 28 array of gray levels.

### Returns
- `Vector{Float32}`: the 784 gray levels, with mean zero and length one.
"""
function image_to_vector(image)::Vector{Float32}
    s = Float32.(vec(permutedims(image))); # permutedims swaps rows and columns, so that vec reads row by row
    s = s .- mean(s);
    return s ./ norm(s);
end

"""
    vector_to_image(s) -> Matrix{Gray{Float32}}

Turn a vector of 784 values back into a 28 × 28 image. The smallest value becomes black, and the largest
value becomes white.

### Arguments
- `s`: a vector of 784 values.

### Returns
- `Matrix{Gray{Float32}}`: the image.
"""
function vector_to_image(s)::Matrix{Gray{Float32}}
    pixels = permutedims(reshape(s, 28, 28));
    darkest = minimum(pixels);
    brightest = maximum(pixels);
    return Gray.((pixels .- darkest) ./ (brightest - darkest));
end

"""
    store(digits, which_digits, number_per_digit) -> Tuple{Matrix{Float32}, Vector{Int}}

Store images of handwritten digits as the columns of a matrix.

### Arguments
- `digits`: a dictionary that maps each digit, from 0 to 9, to its images.
- `which_digits`: the digits to store, for example `0:9` or `[3]`.
- `number_per_digit`: how many images of each digit to store.

### Returns
- `X::Matrix{Float32}`: the stored images, one per column, with 784 rows.
- `labels::Vector{Int}`: the digit in each column of `X`.
"""
function store(digits, which_digits, number_per_digit)

    # initialize -
    X = zeros(Float32, 784, length(which_digits) * number_per_digit);
    labels = zeros(Int, length(which_digits) * number_per_digit);
    column = 0;

    # main loop: one image per pass -
    for digit ∈ which_digits
        for k ∈ 1:number_per_digit
            column += 1;
            X[:, column] = image_to_vector(digits[digit][:, :, k]);
            labels[column] = digit;
        end
    end

    # return -
    return X, labels;
end

"""
    cover(s, fraction) -> Vector{Float32}

Cover the bottom of an image. The covered pixels get the value zero, the mean gray level.

### Arguments
- `s`: an image, as a vector of 784 values read row by row.
- `fraction`: the part of the image to cover, from 0 to 1.

### Returns
- `Vector{Float32}`: the image with its last rows covered.
"""
function cover(s, fraction)::Vector{Float32}
    covered = Float32.(s);
    first_covered_pixel = 28 * round(Int, (1 - fraction) * 28) + 1; # each row has 28 pixels
    covered[first_covered_pixel:end] .= 0;
    return covered;
end

"""
    add_static(s, amount) -> Vector{Float32}

Bury an image in static: add a random number to every pixel.

### Arguments
- `s`: an image, as a vector of 784 values.
- `amount`: the typical size of the random numbers. The gray levels of a stored image have a typical size
  of about 0.04.

### Returns
- `Vector{Float32}`: the image with static.
"""
function add_static(s, amount)::Vector{Float32}
    return Float32.(s .+ amount .* randn(length(s)));
end

"""
    remember(X, s, β; number_of_steps = 10) -> Vector

Apply `attend(X, s, β)` several times in a row. Each pass starts from the result of the pass before it.

### Arguments
- `X`: the stored images, one per column.
- `s`: the damaged image.
- `β`: how much the closest stored images count.
- `number_of_steps`: how many times to apply `attend(...)`.

### Returns
- `Vector`: the restored image.
"""
function remember(X, s, β; number_of_steps = 10)
    s = s ./ norm(s); # give the damaged image length one, like the stored images
    for step ∈ 1:number_of_steps
        s = attend(X, s, β);
    end
    return s;
end

"""
    draw(X, β; number_of_steps = 240, η = 0.2) -> Matrix{Float32}

Draw an image from static. Each step moves the image a fraction `η` of the way toward
`attend(X, s, β)`, and then adds new static. The new static fades from step to step, and the last ten
steps add none.

### Arguments
- `X`: the stored images, one per column.
- `β`: how much the closest stored images count.
- `number_of_steps`: how many steps to take.
- `η`: the fraction of the way that each step moves.

### Returns
- `Matrix{Float32}`: the image after every step, one per column. Column 1 is the static at the start, and
  the last column is the finished drawing.
"""
function draw(X, β; number_of_steps = 240, η = 0.2)::Matrix{Float32}

    # initialize: start from static -
    frames = zeros(Float32, size(X, 1), number_of_steps + 1);
    s = 0.2 .* randn(size(X, 1));
    frames[:, 1] = s;
    static_levels = exp.(range(log(0.1), log(0.01), length = number_of_steps)); # the static fades from 0.1 to 0.01

    # main loop -
    for step ∈ 1:number_of_steps
        s = (1 - η) .* s .+ η .* attend(X, s, β);
        if (step <= number_of_steps - 10)
            s = s .+ static_levels[step] .* randn(size(X, 1));
        end
        frames[:, step + 1] = s;
    end

    # return -
    return frames;
end

"""
    closest(X, s) -> Vector

Find the stored image that is most similar to `s`.

### Arguments
- `X`: the stored images, one per column.
- `s`: an image, as a vector.

### Returns
- `Vector`: the column of `X` with the largest inner product with `s`.
"""
function closest(X, s)
    return X[:, argmax(X' * s)];
end

"""
    draw_number(digits, number, β) -> NamedTuple

Draw every digit of a number from static, and find the stored image closest to each finished drawing. Each
digit has its own matrix of 300 stored images.

### Arguments
- `digits`: a dictionary that maps each digit, from 0 to 9, to its images.
- `number`: the number to draw, as text, for example `"5820"`. The function skips every character that is
  not a digit, for example the slashes of a date.
- `β`: how much the closest stored images count.

### Returns
- `steps`: one matrix from `draw(...)` per digit, with the image after every step.
- `finished`: the finished drawing of each digit.
- `copies`: the stored image closest to each finished drawing.
"""
function draw_number(digits, number, β)

    # initialize -
    steps = Matrix{Float32}[];
    finished = Vector{Float32}[];
    copies = Vector{Float32}[];

    # main loop: one digit per pass -
    for character ∈ number
        if (character ∈ '0':'9')
            X, _ = store(digits, [parse(Int, character)], 300); # the stored images of this digit only
            drawing = draw(X, β);
            push!(steps, drawing);
            push!(finished, drawing[:, end]);
            push!(copies, closest(X, drawing[:, end]));
        end
    end

    # return -
    return (steps = steps, finished = finished, copies = copies);
end

"""
    show_row(images; scale = 5) -> Matrix{Gray{Float32}}

Put images side by side, with a white border around each image.

### Arguments
- `images`: a vector of images, each a vector of 784 values.
- `scale`: the width and height, in screen pixels, of one image pixel.

### Returns
- `Matrix{Gray{Float32}}`: one wide picture, which the notebook displays.
"""
function show_row(images; scale = 5)::Matrix{Gray{Float32}}
    border = 10;
    size_of_image = 28 * scale;
    picture = ones(Gray{Float32}, size_of_image + 2 * border, length(images) * (size_of_image + border) + border);
    for (k, s) ∈ enumerate(images)
        first_column = (k - 1) * (size_of_image + border) + border + 1;
        rows = (border + 1):(border + size_of_image);
        columns = first_column:(first_column + size_of_image - 1);
        picture[rows, columns] = repeat(vector_to_image(s), inner = (scale, scale));
    end
    return picture;
end

"""
    show_movie(drawings, path; number_of_frames = 60) -> Plots.AnimatedGif

Show several drawings side by side as one movie.

### Arguments
- `drawings`: a vector of matrices from `draw(...)`, all with the same number of steps.
- `path`: the file in which to save the movie, a `.gif` file.
- `number_of_frames`: how many of the steps to show.

### Returns
- `Plots.AnimatedGif`: the movie, which the notebook displays.
"""
function show_movie(drawings, path; number_of_frames = 60)

    # pick the steps to show, and hold the last one for two seconds -
    number_of_columns = size(drawings[1], 2);
    steps = round.(Int, range(1, number_of_columns, length = number_of_frames));
    steps = vcat(steps, fill(number_of_columns, 30));

    # draw one frame per step -
    movie = Animation();
    for step ∈ steps
        images = [drawing[:, step] for drawing ∈ drawings];
        picture = show_row(images; scale = 6);
        plot(picture; axis = false, ticks = false, background_color = :white,
            size = (size(picture, 2), size(picture, 1)), margin = 0Plots.mm);
        frame(movie);
    end

    # return -
    return gif(movie, path; fps = 15, show_msg = false);
end
