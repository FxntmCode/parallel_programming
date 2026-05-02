#include <iostream>
#include <vector>
#include <stdexcept>
#include <fstream>
#include <chrono>
#include <Eigen/Dense>
#include <mpi.h>

class Matrix
{
private:
    size_t size_;
    std::vector<double> data_;

public:
    Matrix(size_t rowscols) : size_(rowscols), data_(rowscols * rowscols, 0.0) {}

    // Функция для записи элементов в матрицу
    double &operator()(size_t row, size_t col)
    {
        if (row >= size_ or col >= size_)
        {
            throw std::out_of_range("Индекс вне диапазона");
        }
        return data_[row * size_ + col];
    }

    // Тоже самое, только для чтения
    double operator()(size_t row, size_t col) const
    {
        if (row >= size_ or col >= size_)
        {
            throw std::out_of_range("Индекс вне диапазона");
        }
        return data_[row * size_ + col];
    }

    size_t get_size() const { return size_; }

    void print() const
    {
        for (size_t i = 0; i < size_; ++i)
        {
            for (size_t j = 0; j < size_; ++j)
            {
                std::cout << (*this)(i, j) << "\t";
            }
            std::cout << std::endl;
        }
    }

    double *raw() { return data_.data(); }
    const double *raw() const { return data_.data(); }
};

void multiply_local(const std::vector<double> &local_A,
                    const std::vector<double> &B,
                    std::vector<double> &local_C,
                    int rows, int N)
{
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < N; ++k)
        {
            double a_ik = local_A[i * N + k];
            for (int j = 0; j < N; ++j)
                local_C[i * N + j] += a_ik * B[k * N + j];
        }
}

Matrix read_matrix_from_stream(std::ifstream &file)
{
    size_t N;
    file >> N;

    Matrix matrix(N);

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t j = 0; j < N; ++j)
        {
            file >> matrix(i, j);
        }
    }

    return matrix;
}

void write_matrix_to_file(const std::string &filename, const Matrix &matrix, long long duration)
{

    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error("Не удалось открыть файл для записи: " + filename);
    }

    size_t N = matrix.get_size();

    file << N << "\n";

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t j = 0; j < N; ++j)
        {
            file << matrix(i, j) << "\t";
        }
        file << "\n";
    }
    file << "Время работы программы: " << duration << " мкс";
}

Eigen::MatrixXd create_eigen_matrix(const Matrix &m)
{
    // Использует Eigen для проверки матриц на правильность умножения
    size_t N = m.get_size();
    Eigen::MatrixXd result(N, N);
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            result(i, j) = m(i, j);
        }
    }
    return result;
}

bool verify_result(const Matrix &my_matrix, const Eigen::MatrixXd &eigen_matrix)
{
    /*
    Проверяет результаты вычислений с использованием Eigen:
        Возвращает true если вычисления верны
    */
    Eigen::MatrixXd matrix_to_eigen = create_eigen_matrix(my_matrix);

    double diff = (eigen_matrix - matrix_to_eigen).norm();
    if (diff < 1e-9)
    {
        return true;
    }
    else
    {
        return false;
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 0;

    Matrix A(1), B(1), C(1);

    if (rank == 0)
    {
        std::ifstream file("matrix.txt");
        if (!file.is_open())
            throw std::runtime_error("Не удалось открыть файл");

        A = read_matrix_from_stream(file);
        B = read_matrix_from_stream(file);
        N = (int)A.get_size();
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int rows_per_proc = N / size;

    std::vector<double> local_A(rows_per_proc * N, 0.0);
    std::vector<double> flat_B(N * N, 0.0);
    std::vector<double> local_C(rows_per_proc * N, 0.0);

    std::vector<double> flat_A;
    if (rank == 0)
    {
        flat_A.resize(N * N);
        flat_B.resize(N * N);

        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
            {
                flat_A[i * N + j] = A(i, j);
                flat_B[i * N + j] = B(i, j);
            }
    }

    MPI_Scatter(flat_A.data(), rows_per_proc * N, MPI_DOUBLE,
                local_A.data(), rows_per_proc * N, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Bcast(flat_B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto start = std::chrono::steady_clock::now();

    multiply_local(local_A, flat_B, local_C, rows_per_proc, N);

    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    std::vector<double> flat_C(N * N, 0.0);
    MPI_Gather(local_C.data(), rows_per_proc * N, MPI_DOUBLE,
               flat_C.data(), rows_per_proc * N, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    if (rank == 0)
    {

        C = Matrix(N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                C(i, j) = flat_C[i * N + j];

        // Проверка через Eigen
        Eigen::MatrixXd M = create_eigen_matrix(A);
        Eigen::MatrixXd K = create_eigen_matrix(B);
        Eigen::MatrixXd F = M * K;

        if (verify_result(C, F))
            std::cout << "Проверки выполнены успешно!\n";
        else
            std::cout << "Не удалось пройти проверку на умножение!\n";

        std::cout << "Процессов: " << size << std::endl;
        std::cout << "Time: " << duration.count() << " mcs\n";

        write_matrix_to_file("result.txt", C, duration.count());
    }

    MPI_Finalize();

    return 0;
}
